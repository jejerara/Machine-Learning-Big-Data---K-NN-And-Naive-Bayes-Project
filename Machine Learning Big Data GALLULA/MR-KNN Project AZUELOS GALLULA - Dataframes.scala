// Databricks notebook source
import org.apache.spark.sql.SparkSession
import org.apache.spark.ml.clustering.KMeans
import org.apache.spark.ml.feature.VectorAssembler
import org.apache.spark.ml.evaluation.ClusteringEvaluator

// COMMAND ----------

import spark.implicits._
import org.apache.spark.sql.functions._
import org.apache.spark.sql.expressions.Window
import org.apache.spark.ml.linalg.{Vector, Vectors}

// COMMAND ----------

// MAGIC %sh
// MAGIC wget https://www.dropbox.com/s/9kits2euwawcsj0/iris.data.txt

// COMMAND ----------

// MAGIC %sh
// MAGIC ls

// COMMAND ----------

// MAGIC %sh
// MAGIC pwd

// COMMAND ----------

val lines = sc.textFile("file:///databricks/driver/iris.data.txt")

// COMMAND ----------

// ---------------------------------------------
// STEP 1: Parse the CSV lines into a DataFrame
// ---------------------------------------------

val data = lines
  .filter(_.nonEmpty)
  .map(_.split(","))
  .filter(_.length == 5) // exclude malformed lines
  .map(arr => (arr(0).toDouble, arr(1).toDouble, arr(2).toDouble, arr(3).toDouble, arr(4)))
  .toDF("f1", "f2", "f3", "f4", "label") // create DataFrame

// COMMAND ----------

// ---------------------------------------------
// STEP 2: Assemble features into vector column
// ---------------------------------------------
val assembler = new VectorAssembler()
  .setInputCols(Array("f1", "f2", "f3", "f4"))
  .setOutputCol("features")
val dfWithFeatures = assembler.transform(data)

// COMMAND ----------

// ---------------------------------------------
// STEP 3: Determine K (number of clusters)
// ---------------------------------------------
val K = dfWithFeatures.select("label").distinct().count().toInt // should be 3 for iris

// COMMAND ----------

val sqdistUDF = udf { (a: Vector, b: Vector) => Vectors.sqdist(a, b) }
//distance euclidienne au carre

// COMMAND ----------

val Array(trainDF, testDF) =
  dfWithFeatures.select($"features", $"label").randomSplit(Array(0.8, 0.2), seed = 42L)

val testWithId  = testDF.withColumn("tid", monotonically_increasing_id())
val trainWithPid= trainDF.repartition(8).withColumn("pid", spark_partition_id())


// COMMAND ----------

val cart = trainWithPid
  .crossJoin(
    broadcast(testWithId.select($"tid", $"features".as("xT"), $"label".as("yT")))
  )
  .withColumn("d2", sqdistUDF($"features", $"xT"))
  .select($"pid", $"tid", $"d2", $"label".as("y"))  // y = label du TRAIN

val K = 5
val wLocal = Window.partitionBy($"pid", $"tid").orderBy($"d2".asc, $"y".asc)
val localTopK = cart
  .withColumn("rk", row_number().over(wLocal))
  .where($"rk" <= K)
  .select($"tid", $"pid", $"d2", $"y")


// COMMAND ----------

val wGlobal = Window.partitionBy($"tid").orderBy($"d2".asc, $"y".asc)
val globalTopK = localTopK
  .withColumn("grk", row_number().over(wGlobal))
  .where($"grk" <= K)
  .select($"tid", $"d2", $"y")


// COMMAND ----------

// vote majoritaire (tie-break: label croissant)
val votes = globalTopK.groupBy($"tid", $"y").count()
val wVote = Window.partitionBy($"tid").orderBy($"count".desc, $"y".asc)
val predictionsDF = votes
  .withColumn("r", row_number().over(wVote))
  .where($"r" === 1)
  .select($"tid", $"y".as("yPred"))

val goldDF = testWithId.select($"tid", $"label".as("yTrue"))
val accuracyDF = predictionsDF.join(goldDF, "tid")
  .select(avg( when($"yPred" === $"yTrue", lit(1)).otherwise(lit(0)) ).as("accuracy"))

accuracyDF.show(false)


// COMMAND ----------

import org.apache.spark.sql.functions._
import org.apache.spark.storage.StorageLevel

// --- helper de timing ---
def time[A](name: String)(thunk: => A): A = {
  val t0 = System.nanoTime; val out = thunk; val t1 = System.nanoTime
  println(f"$name took ${(t1 - t0)/1e6}%.2f ms"); out
}

// (facultatif) repartir "à froid" pour une vraie mesure
spark.catalog.clearCache()

// 1) MAP (Top-K locaux par (pid,tid))
val localTopK_t = time("MAP (local top-K)") {
  localTopK.persist(StorageLevel.MEMORY_ONLY)
  localTopK.count()        // ACTION: déclenche la phase Map
  localTopK
}

// 2) REDUCE (fusion Top-K globaux par tid)
val globalTopK_t = time("REDUCE (merge top-K)") {
  globalTopK.persist(StorageLevel.MEMORY_ONLY)
  globalTopK.count()       // ACTION: déclenche la fusion globale
  globalTopK
}

// 3) VOTE (classe majoritaire)
val predictions_t = time("VOTE (predictions)") {
  predictionsDF.persist(StorageLevel.MEMORY_ONLY)
  predictionsDF.count()    // ACTION: déclenche le vote
  predictionsDF
}

// 4) ACCURACY (réutilise predictions déjà matérialisé)
val acc = time("ACCURACY") {
  predictions_t.join(goldDF, "tid")
    .select(avg( when(col("yPred") === col("yTrue"), lit(1)).otherwise(lit(0)) ).as("accuracy"))
    .first().getDouble(0)  // récupère le Double
}
println(f"Accuracy = ${acc*100}%.2f%%")

// 5) END-TO-END (pipeline complet) — WARM
time("END-TO-END (warm)") {
  predictions_t.join(goldDF, "tid")
    .select(avg( when(col("yPred") === col("yTrue"), lit(1)).otherwise(lit(0)) ))
    .count()               // ACTION: traverse tout mais en tirant des caches
}

// 6) END-TO-END (pipeline complet) — COLD
spark.catalog.clearCache()
time("END-TO-END (cold)") {
  predictionsDF.join(goldDF, "tid")
    .select(avg( when(col("yPred") === col("yTrue"), lit(1)).otherwise(lit(0)) ))
    .count()               // ACTION: Map -> Reduce -> Vote -> Join -> agg
}



// COMMAND ----------

// predictionsDF: (tid, yPred)
// goldDF:        (tid, yTrue)

val compDF = predictionsDF.join(goldDF, "tid") // (tid, yPred, yTrue)

// Matrice de confusion
compDF.groupBy($"yTrue", $"yPred").count()
      .orderBy($"yTrue", $"yPred")
      .show(false)

// Precision/Recall/F1 par classe
val labels = compDF.select($"yTrue").distinct().as[String].collect()

labels.foreach { c =>
  val tp = compDF.filter($"yPred" === c && $"yTrue" === c).count()
  val fp = compDF.filter($"yPred" === c && $"yTrue" =!= c).count()
  val fn = compDF.filter($"yPred" =!= c && $"yTrue" === c).count()
  val prec = if (tp+fp==0) 0.0 else tp.toDouble/(tp+fp)
  val rec  = if (tp+fn==0) 0.0 else tp.toDouble/(tp+fn)
  val f1   = if (prec+rec==0) 0.0 else 2*prec*rec/(prec+rec)
  println(f"$c%-15s P=${prec*100}%.2f%%  R=${rec*100}%.2f%%  F1=${f1*100}%.2f%%")
}


// COMMAND ----------

val kGrid = Seq(1,3,5,7,9)
val Kmap  = kGrid.max

// Recalcule localTopK avec Kmap si besoin (fenêtre locale <= Kmap)
val wLocal = Window.partitionBy($"pid", $"tid").orderBy($"d2".asc, $"y".asc)
val localTopK = cart
  .withColumn("rk", row_number().over(wLocal))
  .where($"rk" <= Kmap)
  .select($"tid", $"pid", $"d2", $"y")
  .cache(); localTopK.count()

val goldDF = testWithId.select($"tid", $"label".as("yTrue"))

def timeRet[A](name: String)(f: => A):(A,Double) = {
  val t0=System.nanoTime; val out=f; val t1=System.nanoTime
  val ms=(t1-t0)/1e6; println(f"$name took $ms%.2f ms"); (out,ms)
}

kGrid.foreach{ kTry =>
  val wGlobal = Window.partitionBy($"tid").orderBy($"d2".asc, $"y".asc)
  val globalTopK_k = localTopK
    .withColumn("grk", row_number().over(wGlobal))
    .where($"grk" <= kTry)
    .select($"tid", $"d2", $"y")

  val (acc, ms) = timeRet(s"PREDICT+ACC (K=$kTry)"){
    val votes = globalTopK_k.groupBy($"tid", $"y").count()
    val wVote = Window.partitionBy($"tid").orderBy($"count".desc, $"y".asc)
    val preds = votes.withColumn("r", row_number().over(wVote))
                     .where($"r"===1).select($"tid", $"y".as("yPred"))
    preds.join(goldDF, "tid")
         .select(avg(when($"yPred"===$"yTrue",1).otherwise(0))) // accuracy
         .first().getDouble(0)
  }
  println(f"K=$kTry%2d  Acc=${acc*100}%.2f%%")
}

localTopK.unpersist()


// COMMAND ----------

// MAGIC %sh
// MAGIC echo "CPU cores:" && nproc
// MAGIC echo "RAM:" && free -h
// MAGIC

// COMMAND ----------

