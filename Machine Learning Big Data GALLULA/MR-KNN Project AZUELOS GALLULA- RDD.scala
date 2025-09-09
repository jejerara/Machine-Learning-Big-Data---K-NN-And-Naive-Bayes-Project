// Databricks notebook source
// MAGIC %md
// MAGIC IMPLEMENTATION DE K-NN (MR kNN) :

// COMMAND ----------

import org.apache.spark.rdd.RDD
import scala.math.pow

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

val rdd = sc.textFile("file:///databricks/driver/iris.data.txt")

// COMMAND ----------

rdd.take(5)

// COMMAND ----------

val data = rdd
  .filter(_.trim.nonEmpty)
  .map {s => // s c'est la ligne qui contient un exemple
  val a = s.split(",")
  val x = Array(a(0), a(1), a(2), a(3)).map(_.toDouble) //on convertit en Array[double] les 4 premieres colonnes
  val y = a(4) //c'est le label
  (x, y) //on renvoie un tuple donnees, label
  }

// COMMAND ----------

data.take(5)

// COMMAND ----------

//On va séparer en train et val (qu'on appelle test): 
val Array(train, test) = data.randomSplit(Array(0.8, 0.2), seed = 42L)

// COMMAND ----------

train.take(3)

// COMMAND ----------

//Le K qu'on choisit ici correspond au nombre de labels uniques 
val uniqueLabels = data.map(_._2).distinct() //le 2e element du tuple c'ets le label
val K = uniqueLabels.count().toInt

// COMMAND ----------

//Distance euclidienne (car c'est elle qui est utilisée dans le papier de recherche)
def euclidSq(a: Array[Double], b: Array[Double]): Double = {
  require(a.length == b.length)
  var s = 0.0; var i = 0
  while (i < a.length) { val d = a(i) - b(i); s += d*d; i += 1 }
  s // distance euclidienne^2
}

//on utilise la distance au carre pcq c'est plus rapide

def euclid(a: Array[Double], b: Array[Double]): Double =
  math.sqrt(euclidSq(a, b))  // seulement si tu en as besoin, meilleure de garder au carre pour les perf


// COMMAND ----------

test.getNumPartitions

// COMMAND ----------

println(s"partitions train = ${train.getNumPartitions}")
println(s"defaultParallelism = ${sc.defaultParallelism}")


// COMMAND ----------

val trainP = train.repartition(4).cache()  // on decoupe train en 4 partitions, force un peu de parallélisme et évite les recalculs
trainP.count() //l'action va permettre d'activer la mise en cache
val testList = test.collect().zipWithIndex.map{ case ((x,y), idx) => (idx, x, y) } // (tid, xTest, yTest): on met un id à chaque point test avec x c'est les coordonnees et y le label et idx l'id du point
val bcTest = sc.broadcast(testList)  // pourquoi : chaque partition du train a besoin du test
//broadcast : on envoie une copie de testList à chaque executeur --> permet de simplifier Map 


// COMMAND ----------

// MAGIC %md
// MAGIC Pour chaque point xtest de testList/bcTest, on doit : 
// MAGIC - calculer la distance entre xtest et tous les points de TRj (une partition du train)
// MAGIC - garder les k plus proches voisins
// MAGIC

// COMMAND ----------

// ===== Helper minimal : maintenir une petite liste triée de taille ≤ K
def insertTopK(k: Int, curr: List[(Double, String)], cand: (Double, String)): List[(Double, String)] = {
  //k c'est le nombre de voisins qu'on garde
  // curr : liste actuelle des voisins (dist^2, label), déjà triée croissante
  // cand : nouveau candidat = (distance^2, label du point train)
  val m = (cand :: curr).sortBy(_._1)      // liste triee par distance^2 croissante (1 c'est la 1e composante du tuple: distance**2)
  if (m.length <= k) m else m.take(k)
}

// COMMAND ----------

trainP.take(5)

// COMMAND ----------

val partial: RDD[(Int, List[(Double, String)])] = //au debut il a l'indice, et array( coordonnees, label)
  trainP.mapPartitions { it =>
    val tests = bcTest.value                         // Array[(tid, xTest, yTest)] : on recupere le test broadcasté
    val n     = tests.length //nbre de points test 
    val topKPerTest = Array.fill(n)(List.empty[(Double, String)]) //on cree un tableau de n listes qui va contenir des tuples (distance², labelDuTrain), il est de la meme taille que test = n : La case i contiendra à la fin les K meilleurs voisins locaux du test numéro i (dans cette partition).
    it.foreach { case (xTr, yTr) => //on parcourt tous les points du trainP qui sont de la forme (features, label)
      var i = 0
      while (i < n) {
        val (tid, xT, _) = tests(i) //on recupere l'id et les coordonnees de tests(i), on n'a pas besoin du label ici
        val d2 = euclidSq(xTr, xT)              // distance^2(xTest, xTr) entre le train et le test 
        topKPerTest(i) = insertTopK(K, topKPerTest(i), (d2, yTr)) //on remet dans l'ordre la liste des k voisins du test i 
        //pour chaque test i, topKPerTest(i) contient ses K voisins locaux dans cette partition
        i += 1
      }
    }
    Iterator.tabulate(n)(i => (tests(i)._1, topKPerTest(i)))   // (tid, List[(dist^2, label)])
    //Emettre pour chaque test son paquet de K voisins locaux (trouvés dans la partition courante).

  }


// COMMAND ----------

// MAGIC %md
// MAGIC Phase reduce (operation):

// COMMAND ----------

// fusion de deux listes déjà triées (dist croissante), on garde K meilleurs
// Complexité : O(k) au pire
def mergeTopK(k: Int, a: List[(Double,String)], b: List[(Double,String)]): List[(Double,String)] = {
  @annotation.tailrec //annotation qui dit au compilateur : “vérifie que la fonction juste en dessous est récursive terminale (tail-rec) et optimise-la”
  def loop(i: List[(Double,String)], j: List[(Double,String)], acc: List[(Double,String)]): List[(Double,String)] =
  // i va parcourir la liste a 
  // j va parcourir la liste b 
  // acc accumule le résultat en sens inverse (on y met la tête d’abord pour être O(1) par ajout)
    if (acc.length >= k || (i.isEmpty && j.isEmpty)) acc.reverse // on ne veut pas plus de k element et on s'arrete aussi si les 2 listes sont vides car il n'y a plus rien a merge 
    //on renverse car on a considere acc dans le sens inverse
    else if (j.isEmpty || (i.nonEmpty && i.head._1 <= j.head._1)) loop(i.tail, j, i.head :: acc) 
    // si la distance de i < distance de j : on prend i on l'ajoute devant acc et on avance dans i 
    // on prend i 
    // on retire le premier element de i (i.tail)
    // on laisse j tel quel
    // on empile l’élément choisi (i.head) dans l’accumulateur acc via ::
    else loop(i, j.tail, j.head :: acc)
    // Sinon, on prend la tête de j (elle est plus petite), on l’ajoute à acc, et on avance dans j
  loop(a, b, Nil) //On lance la boucle avec a, b et un accumulateur vide
}

// i.head : le 1e element de la liste i
// i.tail : la liste i sans son premier élément

val globalTopK: RDD[(Int, List[(Double, String)])] =
  partial.reduceByKey((a,b) => mergeTopK(K, a, b))


//partial est un RDD[(Int, List[(Double,String)])] émis par la phase Map.
  //La clé Int = tid (l’id d’un point test).
  //La valeur = la liste triée des K meilleurs locaux (de test) trouvés dans une partition du train (TR_j)
  // sous cette forme (tid, List[(dist^2, label)])

//reducebykey : on regroupe tous ceux qui ont le meme id de test 
//reducebykey va prendre deux listes de partial qui ont la meme key (l'id du test) et va les fusionner en ne gardant que les K meilleurs voisins (cad les K plus petites distances)


// COMMAND ----------

// MAGIC %md
// MAGIC Phase de clean up : 

// COMMAND ----------


def vote(labels: Iterable[String]): String = {
  //Entrée : labels = la liste des étiquettes (labels) des K voisins globaux d’un test
  //Sortie : le label qui a la majorité

  // Compte des labels: Map[label -> fréquence]
  val counts: Map[String, Int] = //ex. Map("setosa" -> List("setosa","setosa"), "versicolor" -> List("versicolor"))
    labels.groupBy(identity).map { case (lab, xs) => lab -> xs.size }
  //on a la liste des labels 
  //on regroupe ceux qui sont identiques ensembles
  //xs c'est la liste de toutes les occurences de ce label
  //on construit un couple (label, compteur)

  val m = counts.values.max //frequence maximale parmis les labels
  // Tous les labels qui atteignent la fréquence max, puis tie-break déterministe
  counts.collect { case (lab, n) if n == m => lab }.min
  // tie-break déterministe
  //On garde les labels dont le compte == m (les co-gagnants en cas d’égalité).
  //.min choisit le label lexicographiquement plus petit pour départager (tie-break déterministe)
}


val predictions: RDD[(Int, String)] =
  globalTopK.mapValues(hits => vote(hits.map(_._2)))


//globalTopK est un RDD[(tid, List[(dist**2, labelTrain)])] : pour chaque test tid, on a la liste de ses K voisins globaux (triés)
//on garde la cle tid et on va appliquer a la valeur de globaltopk cad List[(dist**2, labelTrain)]: 
//hits c'est toutes les valeurs pour un meme test
// on passe de List[(Double, String)] à List[String] pcq on veut garder que les labeks (donc la liste des labels), on n'a pas beosin des distances 
//on applique le vote pour obtenir le vote majoritaire


// COMMAND ----------

// MAGIC %md
// MAGIC voir les resultats:

// COMMAND ----------

predictions.take(10).foreach(println)

// COMMAND ----------

import org.apache.spark.storage.StorageLevel

// Petit helper pour chronométrer
def time[A](name: String)(body: => A): A = {
  val t0 = System.nanoTime
  val out = body
  val t1 = System.nanoTime
  println(f"$name took ${(t1 - t0)/1e6}%.2f ms")
  out
}

// 0) Remettre "à froid" sans recréer de variables
try partial.unpersist(true) catch { case _: Throwable => () }
try globalTopK.unpersist(true) catch { case _: Throwable => () }
try predictions.unpersist(true) catch { case _: Throwable => () }
try trainP.unpersist(true) catch { case _: Throwable => () } // si tu avais cache() trainP

// 1) MAP (top-K locaux) — mesure + cache pour la suite
time("MAP (top-K locaux)") {
  partial.persist(StorageLevel.MEMORY_ONLY)
  partial.count() // action: exécute la phase Map
}

// 2) REDUCE (fusion top-K) — mesure + cache pour la suite
time("REDUCE (merge top-K)") {
  globalTopK.persist(StorageLevel.MEMORY_ONLY)
  globalTopK.count() // action: exécute la phase Reduce
}

// 3) VOTE (prédictions) — mesure + cache pour la suite
time("VOTE (prédictions)") {
  predictions.persist(StorageLevel.MEMORY_ONLY)
  predictions.count() // action: exécute la phase Vote
}

// 4) ACCURACY (réutilise predictions déjà matérialisé)
val gold = sc.parallelize(bcTest.value.map{ case (tid, _, yTrue) => (tid, yTrue) })
val acc = time("ACCURACY") {
  predictions.join(gold)
    .map{ case (_, (yp, yt)) => if (yp == yt) 1 else 0 }
    .mean()
}
println(f"Accuracy = ${acc*100}%.2f%%")

// 5A) END-TO-END (chaud) : traverse tout le DAG déjà materialisé en partie
time("END-TO-END (warm)") {
  predictions.join(gold)
    .map{ case (_, (yp, yt)) => if (yp == yt) 1 else 0 }
    .mean()  // action
}

// 5B) END-TO-END (à froid) : vider les caches puis relancer une exécution complète
try partial.unpersist(true) catch { case _: Throwable => () }
try globalTopK.unpersist(true) catch { case _: Throwable => () }
try predictions.unpersist(true) catch { case _: Throwable => () }
try trainP.unpersist(true) catch { case _: Throwable => () }

time("END-TO-END (cold)") {
  predictions.join(gold)
    .map{ case (_, (yp, yt)) => if (yp == yt) 1 else 0 }
    .mean()  // action qui déclenche Map -> Reduce -> Vote -> Join -> Mean
}


// COMMAND ----------

// MAGIC %md
// MAGIC comparer aux vrais labels et voir l'accuracy: 

// COMMAND ----------

// Vrais labels (à partir du broadcast que tu as déjà)
val gold: RDD[(Int, String)] =
  sc.parallelize(bcTest.value.map{ case (tid, _, yTrue) => (tid, yTrue) })

// Joindre prédictions & vérité terrain
val comp: RDD[(Int, (String, String))] =  // (tid, (yPred, yTrue))
  predictions.join(gold)

// Accuracy globale
val acc: Double =
  comp.map{ case (_, (yp, yt)) => if (yp == yt) 1 else 0 }.mean()

println(f"Accuracy = ${acc*100}%.2f%%")

// Voir 10 lignes (tid, yPred, yTrue)
comp.take(10).foreach{ case (tid, (yp, yt)) => println(s"tid=$tid  pred=$yp  true=$yt") }


// COMMAND ----------

// MAGIC %md
// MAGIC Scalabilité / parallélisme (temps vs nb de partitions)

// COMMAND ----------

def endToEndAcc(trainRDD: RDD[(Array[Double], String)]): Double = {
  // Recrée partial/globalTopK/predictions à partir de "trainRDD"
  val tests = bcTest.value; val n = tests.length
  val partial = trainRDD.mapPartitions { it =>
    val topKPerTest = Array.fill(n)(List.empty[(Double,String)])
    it.foreach { case (xTr,yTr) =>
      var i=0; while(i<n){ val (tid,xT,_) = tests(i); 
        val d2 = euclidSq(xTr,xT); topKPerTest(i) = insertTopK(K, topKPerTest(i), (d2,yTr)); i+=1 }
    }
    Iterator.tabulate(n)(i => (tests(i)._1, topKPerTest(i)))
  }
  val globalTopK = partial.reduceByKey((a,b)=>mergeTopK(K,a,b))
  val predictions = globalTopK.mapValues(h => vote(h.map(_._2)))
  val gold = sc.parallelize(tests.map{ case (tid,_,y)=> (tid,y) })
  predictions.join(gold).map{ case (_, (yp,yt)) => if (yp==yt) 1 else 0 }.mean()
}

Seq(2,4,8,16).foreach { p =>
  val trainP = train.repartition(p) // même variable si tu veux, mais réassigne-la
  sc.getPersistentRDDs.values.foreach(_.unpersist(true)) // "à froid"
  time(s"END-TO-END with $p partitions") { endToEndAcc(trainP) }
}


// COMMAND ----------

// MAGIC %md
// MAGIC On voit bien ici que c'est nb de partitions = 4 qui donne le meilleur nombre de partitions

// COMMAND ----------

val comp = predictions.join(sc.parallelize(bcTest.value.map{ case (tid,_,y)=> (tid,y) }))

// Confusion
comp.map{ case (_, (yp, yt)) => ((yt, yp), 1) }
    .reduceByKey(_+_).collect()
    .foreach{ case ((yt, yp), n) => println(f"$yt -> $yp : $n%d") }

// P/R/F1 par classe
val labels = comp.map{ case (_,(_,yt)) => yt }.distinct().collect()
labels.foreach { c =>
  val tp = comp.filter{ case (_, (yp, yt)) => yp==c && yt==c }.count()
  val fp = comp.filter{ case (_, (yp, yt)) => yp==c && yt!=c }.count()
  val fn = comp.filter{ case (_, (yp, yt)) => yp!=c && yt==c }.count()
  val prec = if (tp+fp==0) 0.0 else tp.toDouble/(tp+fp)
  val rec  = if (tp+fn==0) 0.0 else tp.toDouble/(tp+fn)
  val f1   = if (prec+rec==0) 0.0 else 2*prec*rec/(prec+rec)
  println(f"$c%-15s P=${prec*100}%.2f%%  R=${rec*100}%.2f%%  F1=${f1*100}%.2f%%")
}


// COMMAND ----------

// MAGIC %md
// MAGIC Vrai label --> Label predit : nb 
// MAGIC \n
// MAGIC donc il y a 3 erreurs
// MAGIC
// MAGIC Setosa : parfait.
// MAGIC
// MAGIC Versicolor vs Virginica : quelques confusions bidirectionnelles (classique sur Iris).
// MAGIC
// MAGIC

// COMMAND ----------

// ---- K à comparer
val kGrid = Seq(1, 3, 5, 7, 9)
val Kmap  = kGrid.max   // on fera la phase Map avec ce Kmax

// ---- util de timing (retourne aussi la valeur mesurée)
def timeRet[A](name: String)(body: => A): (A, Double) = {
  val t0 = System.nanoTime; val out = body; val t1 = System.nanoTime
  val ms = (t1 - t0)/1e6
  println(f"$name took $ms%.2f ms")
  (out, ms)
}

// ---- (re)faire la PHASE MAP UNE SEULE FOIS avec Kmap
// (on réutilise la même structure que ta phase Map, en remplaçant K -> Kmap)
val partial =
  trainP.mapPartitions { it =>
    val tests = bcTest.value
    val n     = tests.length
    val topKPerTest = Array.fill(n)(List.empty[(Double, String)])
    it.foreach { case (xTr, yTr) =>
      var i = 0
      while (i < n) {
        val (tid, xT, _) = tests(i)
        val d2 = euclidSq(xTr, xT)
        topKPerTest(i) = insertTopK(Kmap, topKPerTest(i), (d2, yTr))
        i += 1
      }
    }
    Iterator.tabulate(n)(i => (tests(i)._1, topKPerTest(i)))
  }.persist()

partial.count()  // matérialise la phase Map une seule fois

// ---- vérité terrain
val gold = sc.parallelize(bcTest.value.map{ case (tid, _, y) => (tid, y) })

// ---- boucle d'évaluation pour chaque kTry
kGrid.foreach { kTry =>
  // Reduce + prédiction + accuracy, avec timing end-to-end pour ce kTry
  val (accK, ms) = timeRet(s"PREDICT+ACC (K=$kTry)") {
    val gTopK  = partial.reduceByKey((a,b) => mergeTopK(kTry, a, b))
    val preds  = gTopK.mapValues(h => vote(h.take(kTry).map(_._2)))
    preds.join(gold)
         .map{ case (_, (yp, yt)) => if (yp==yt) 1 else 0 }
         .mean()
  }
  println(f"K=$kTry%2d  Accuracy=${accK*100}%.2f%%")
}

// (optionnel) nettoyer
partial.unpersist()


// COMMAND ----------

bcTest.destroy()   // quand tu n'en as plus besoin


// COMMAND ----------

// MAGIC %md
// MAGIC SPARK ML : MR KNN

// COMMAND ----------

// ==============================
// Imports
// ==============================
import org.apache.spark.sql.{DataFrame, Dataset}
import org.apache.spark.sql.functions._
import org.apache.spark.sql.expressions.Window
import org.apache.spark.ml.{Estimator, Model, Pipeline}
import org.apache.spark.ml.param._
import org.apache.spark.ml.util._
import org.apache.spark.ml.linalg.{Vector, Vectors}
import org.apache.spark.ml.feature.VectorAssembler

// ==============================
// MR-kNN (Estimator + Model) avec SETTERS
// ==============================
trait MRKNNParams extends Params {
  final val featuresCol   = new Param[String](this, "featuresCol", "features column")
  final val labelCol      = new Param[String](this, "labelCol", "label column")
  final val predictionCol = new Param[String](this, "predictionCol", "prediction column")
  final val k             = new IntParam(this, "k", "k neighbors", ParamValidators.gtEq(1))
  final val numPartitions = new IntParam(this, "numPartitions", "train partitions", ParamValidators.gtEq(1))
  final val weighted      = new BooleanParam(this, "weighted", "distance-weighted vote")

  // valeurs par défaut
  setDefault(featuresCol -> "features", labelCol -> "label",
             predictionCol -> "prediction", k -> 5, numPartitions -> 2, weighted -> false)

  // --- SETTERS conviviaux ---
  def setFeaturesCol(value: String): this.type = set(featuresCol, value)
  def setLabelCol(value: String): this.type = set(labelCol, value)
  def setPredictionCol(value: String): this.type = set(predictionCol, value)
  def setK(value: Int): this.type = set(k, value)
  def setNumPartitions(value: Int): this.type = set(numPartitions, value)
  def setWeighted(value: Boolean): this.type = set(weighted, value)
}

class MRKNNClassifier(override val uid: String)
  extends Estimator[MRKNNClassificationModel] with MRKNNParams with DefaultParamsWritable {

  def this() = this(Identifiable.randomUID("mrknn"))

  override def fit(dataset: Dataset[_]): MRKNNClassificationModel = {
    val train = dataset.select(col($(featuresCol)).as("features"), col($(labelCol)).as("label"))
    new MRKNNClassificationModel(uid, train)
      .setParent(this)
      .set(featuresCol, $(featuresCol))
      .set(labelCol, $(labelCol))
      .set(predictionCol, $(predictionCol))
      .set(k, $(k))
      .set(numPartitions, $(numPartitions))
      .set(weighted, $(weighted))
  }

  override def copy(extra: ParamMap): MRKNNClassifier = defaultCopy(extra)
  override def transformSchema(schema: org.apache.spark.sql.types.StructType) = schema
}

class MRKNNClassificationModel(
  override val uid: String,
  val trainDF: DataFrame
) extends Model[MRKNNClassificationModel]
     with MRKNNParams
     with DefaultParamsReadable[MRKNNClassificationModel] {

  private val sqdist = udf { (a: Vector, b: Vector) => Vectors.sqdist(a, b) }

  override def transform(dataset: Dataset[_]): DataFrame = {
    val spark = dataset.sparkSession
    import spark.implicits._

    // Test + ids
    val testDF     = dataset.select(col($(featuresCol)).as("features"), col($(labelCol)).as("yTrue"))
    val testWithId = testDF.withColumn("tid", monotonically_increasing_id())

    // Train partitionné (pid)
    val trainWithPid = trainDF.repartition($(numPartitions)).withColumn("pid", spark_partition_id())

    // ============== MAP (Top-K locaux par (pid, tid)) ==============
    val cart = trainWithPid
      .crossJoin(broadcast(testWithId.select($"tid", $"features".as("xT"), $"yTrue")))
      .withColumn("d2", sqdist($"features", $"xT"))
      .select($"pid", $"tid", $"d2", $"label".as("y"))

    val wLocal = Window.partitionBy($"pid", $"tid").orderBy($"d2".asc, $"y".asc)
    val localTopK = cart.withColumn("rk", row_number().over(wLocal))
                        .where($"rk" <= $(k))
                        .select($"tid", $"pid", $"d2", $"y")

    // ============== REDUCE (Top-K globaux par tid) ==============
    val wGlobal = Window.partitionBy($"tid").orderBy($"d2".asc, $"y".asc)
    val globalTopK = localTopK.withColumn("grk", row_number().over(wGlobal))
                              .where($"grk" <= $(k))
                              .select($"tid", $"d2", $"y")

    // ============== DECISION (vote majoritaire ou pondéré) ==============
    val predictions =
      if ($(weighted)) {
        val eps = 1e-9
        val weights = globalTopK
          .withColumn("w", lit(1.0) / (sqrt(col("d2")) + lit(eps))) // << correction Double/Column
          .groupBy($"tid", $"y").agg(sum($"w").as("score"))

        val w = Window.partitionBy($"tid").orderBy($"score".desc, $"y".asc)
        weights.withColumn("r", row_number().over(w)).where($"r"===1)
               .select($"tid", $"y".as($(predictionCol)))
      } else {
        val votes = globalTopK.groupBy($"tid", $"y").count()
        val w = Window.partitionBy($"tid").orderBy($"count".desc, $"y".asc)
        votes.withColumn("r", row_number().over(w)).where($"r"===1)
             .select($"tid", $"y".as($(predictionCol)))
      }

    testWithId.join(predictions, "tid")
              .drop("tid")
              .withColumnRenamed("yTrue", $(labelCol))
  }

  override def copy(extra: ParamMap): MRKNNClassificationModel = defaultCopy(extra)
  override def transformSchema(schema: org.apache.spark.sql.types.StructType) = schema
}

// ==============================
// Données IRIS -> features + split
// ==============================
val lines = sc.textFile("file:///databricks/driver/iris.data.txt")
val dfRaw = lines.filter(_.nonEmpty).map(_.split(",")).filter(_.length==5)
  .map(a => (a(0).toDouble, a(1).toDouble, a(2).toDouble, a(3).toDouble, a(4)))
  .toDF("f1","f2","f3","f4","label")

val assembler = new VectorAssembler().setInputCols(Array("f1","f2","f3","f4")).setOutputCol("features")
val dfWithFeatures = assembler.transform(dfRaw).select($"features",$"label")
val Array(trainDF, testDF) = dfWithFeatures.randomSplit(Array(0.7,0.3), seed=42L)

// ==============================
// Helper de timing (forcer le type !)
// ==============================
def time[A](name: String)(body: => A): (A, Double) = {
  val t0 = System.nanoTime
  val out = body
  val ms = (System.nanoTime - t0) / 1e6
  println(f"$name took $ms%.2f ms")
  (out, ms)
}

// ==============================
// Fit / Transform / Accuracy (types explicités)
// ==============================
val mrknn = new MRKNNClassifier()
  .setFeaturesCol("features")
  .setLabelCol("label")
  .setPredictionCol("prediction")
  .setK(5)
  .setNumPartitions(2)   // 2 cœurs
  .setWeighted(false)    // true pour vote pondéré

val (model, tFit) = time[MRKNNClassificationModel]("FIT (MR-kNN)") {
  mrknn.fit(trainDF)
}

val (predDF, tPredict) = time[DataFrame]("TRANSFORM (predict)") {
  val out = model.transform(testDF).cache()
  out.count() // matérialise pour un timing honnête
  out
}

val (acc, tAcc) = time[Double]("ACCURACY") {
  predDF.select( avg( when(col("prediction") === col("label"), lit(1)).otherwise(lit(0)) ) )
        .first().getDouble(0)
}
println(f"Accuracy = ${acc*100}%.2f%%")


// COMMAND ----------

// MAGIC %md
// MAGIC Scalabilité : 

// COMMAND ----------

val factor = 10
val noiseStd = 0.02

val biggerNoisy = data.mapPartitionsWithIndex { case (pid, it) =>
  val rng = new java.util.Random(42L ^ pid.toLong) // reproductible
  it.flatMap { case (x, y) =>
    Iterator.fill(factor) {
      val z = x.clone()
      var i = 0
      while (i < z.length) { z(i) = z(i) + noiseStd * rng.nextGaussian(); i += 1 }
      (z, y)
    }
  }
}


// COMMAND ----------

val data = biggerNoisy

// COMMAND ----------

data.take(200)

// COMMAND ----------

// MAGIC %md
// MAGIC