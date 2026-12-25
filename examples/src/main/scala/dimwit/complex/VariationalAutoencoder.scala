package dimwit.examples.complex.vae

import dimwit.*
import dimwit.tensortree.TreeOf.*
import dimwit.autodiff.*
import dimwit.optimizer.GradientDescent
import dimwit.python.PyBridge.toPyTensor
import dimwit.random.Random
import dimwit.random.Random.Key
import dimwit.stats.Normal
import dimwit.examples.dataset.MNISTLoader

import MNISTLoader.Sample
import MNISTLoader.TrainSample
import MNISTLoader.TestSample
import MNISTLoader.Height
import MNISTLoader.Width
type Pixel = Height |*| Width
type ReconstructedPixel = Height |*| Width

trait EHidden1 derives Label
trait EHidden2 derives Label

trait Latent derives Label

trait DHidden1 derives Label
trait DHidden2 derives Label

def timed[A](template: String)(block: => A): A =
  val t0 = System.currentTimeMillis()
  val result = block
  println(s"$template took ${System.currentTimeMillis() - t0} ms")
  result

object LinearLayer:

  case class Params[In, Out](weight: Tensor2[In, Out, Float32], bias: Tensor1[Out, Float32])

  object Params:
    given [I: Label, O: Label]: TensorTree[Params[I, O]] = TensorTree.derived

    def apply[In: Label, Out: Label](paramKey: Key)(
        inputDim: AxisExtent[In],
        outputDim: AxisExtent[Out]
    ): Params[In, Out] =
      Params(
        weight = Normal.standardNormal(Shape(inputDim, outputDim)).sample(paramKey),
        bias = Tensor(Shape(outputDim)).fill(0.0f)
      )

case class LinearLayer[In: Label, Out: Label](params: LinearLayer.Params[In, Out]) extends Function[Tensor1[In, Float32], Tensor1[Out, Float32]]:
  override def apply(x: Tensor1[In, Float32]): Tensor1[Out, Float32] =
    import params.{weight, bias}
    x.dot(Axis[In])(weight) + bias

class Encoder(p: Encoder.Params):

  val layer1 = LinearLayer(p.layer1)
  val layer2 = LinearLayer(p.layer2)
  val meanLayer = LinearLayer(p.meanLayer)
  val logVarLayer = LinearLayer(p.logVarLayer)

  def apply(v: Tensor1[Pixel, Float32]): (Tensor1[Latent, Float32], Tensor1[Latent, Float32]) =
    val h1 = layer1(v).relu
    val h2 = layer2(h1).relu
    val mean = meanLayer(h2)
    val logVar = logVarLayer(h2).clip(-10f, 10f)
    (mean, logVar)

object Encoder:
  case class Params(
      layer1: LinearLayer.Params[Pixel, EHidden1],
      layer2: LinearLayer.Params[EHidden1, EHidden2],
      meanLayer: LinearLayer.Params[EHidden2, Latent],
      logVarLayer: LinearLayer.Params[EHidden2, Latent]
  )

class Decoder(p: Decoder.Params):

  val layer1 = LinearLayer(p.layer1)
  val layer2 = LinearLayer(p.layer2)
  val outputLayer = LinearLayer(p.outputLayer)

  def apply(v: Tensor1[Latent, Float32]): Tensor1[ReconstructedPixel, Float32] =
    val h1 = layer1(v).relu
    val h2 = layer2(h1).relu
    outputLayer(h2).sigmoid

object Decoder:
  case class Params(
      layer1: LinearLayer.Params[Latent, DHidden1],
      layer2: LinearLayer.Params[DHidden1, DHidden2],
      outputLayer: LinearLayer.Params[DHidden2, ReconstructedPixel]
  )

def reparametrize(mean: Tensor1[Latent, Float32], logVar: Tensor1[Latent, Float32], key: Random.Key): Tensor1[Latent, Float32] =
  val std = (logVar *! 0.5f).exp
  Normal(mean, std).sample(key)

case class VariationalAutoencoder(params: VariationalAutoencoder.Params):

  val encoder = Encoder(params.encoderParams)
  val decoder = Decoder(params.decoderParams)

  def apply(pixels: Tensor1[Pixel, Float32], key: Random.Key): (Tensor1[ReconstructedPixel, Float32], Tensor1[Latent, Float32], Tensor1[Latent, Float32]) =
    val (mean, logVar) = encoder(pixels)
    val latent = reparametrize(mean, logVar, key)
    val reconstructedPixels = decoder(latent)
    (reconstructedPixels, mean, logVar)

  def loss(original: Tensor1[Pixel, Float32], key: Random.Key): Tensor0[Float32] =
    val (reconstructedPixels, mean, logVar) = apply(original, key)
    val eps = 1e-5f
    val reconstructionLoss = -((original * (reconstructedPixels +! eps).log) + ((1f -! original) * (1f -! reconstructedPixels +! eps).log)).sum
    val kldLoss = -0.5f * (1f +! logVar - mean.pow(2f) - logVar.exp).sum
    reconstructionLoss + kldLoss

object VariationalAutoencoder:
  case class Params(
      encoderParams: Encoder.Params,
      decoderParams: Decoder.Params
  )

object VariationalAutoencoderExample:

  def main(args: Array[String]): Unit =
    dimwit.initialize()

    /*
     * Configuration and Setup
     */
    val learningRate = 5e-4f

    val numTestSamples = 9728
    val batchSize = 256
    val numSamples = 59904
    val numEpochs = 100

    // One independent key per purpose, derived from a single root key
    val rootKey = Random.Key(42)
    val initKey = rootKey.foldIn(0)
    val trainKey = rootKey.foldIn(1)
    val evalKey = rootKey.foldIn(2)
    val reconstructKey = rootKey.foldIn(3)
    val sampleKey = rootKey.foldIn(4)

    val (trainImages, _) = MNISTLoader.createTrainingDataset(maxSamples = Some(numSamples)).get
    val (testImages, _) = MNISTLoader.createTestDataset(maxSamples = Some(numTestSamples)).get

    val heightDim = Axis[Height] -> 28
    val widthDim = Axis[Width] -> 28
    val heightWidthDim = Axis[Height |*| Width] -> (heightDim.size * widthDim.size)
    val EHidden1Dim = Axis[EHidden1] -> 512
    val EHidden2Dim = Axis[EHidden2] -> 256
    val latentDim = Axis[Latent] -> 20
    val meanLatentDim = Axis[Latent] -> 20
    val logVarLatentDim = Axis[Latent] -> 20
    val DHidden1Dim = Axis[DHidden1] -> 256
    val DHidden2Dim = Axis[DHidden2] -> 512
    val ReconstructedPixelDim = Axis[ReconstructedPixel] -> (heightDim.size * widthDim.size)

    import VariationalAutoencoder.Params

    /*
     * Initialize the model parameters
     */
    val initKeys = initKey.split(7)
    val encoderParams = Encoder.Params(
      LinearLayer.Params(initKeys(0))(
        heightWidthDim,
        EHidden1Dim
      ),
      LinearLayer.Params(initKeys(1))(
        EHidden1Dim,
        EHidden2Dim
      ),
      LinearLayer.Params(initKeys(2))(
        EHidden2Dim,
        meanLatentDim
      ),
      LinearLayer.Params(initKeys(3))(
        EHidden2Dim,
        logVarLatentDim
      )
    )
    val decoderParams = Decoder.Params(
      LinearLayer.Params[Latent, DHidden1](initKeys(4))(
        latentDim,
        DHidden1Dim
      ),
      LinearLayer.Params[DHidden1, DHidden2](initKeys(5))(
        DHidden1Dim,
        DHidden2Dim
      ),
      LinearLayer.Params[DHidden2, ReconstructedPixel](initKeys(6))(
        DHidden2Dim,
        ReconstructedPixelDim
      )
    )

    /*
     * Training
     */
    def batchLoss[S <: Sample: Label](key: Random.Key, trainData: Tensor3[S, Height, Width, Float32])(params: Params): Tensor0[Float32] =
      val vae = VariationalAutoencoder(params)
      val batchSize = trainData.shape.extent(Axis[S]).size
      val keys = key.splitToTensor(Axis[S] -> batchSize)
      val losses = zipvmap(Axis[S])(trainData, keys):
        case (sample, key) =>
          vae.loss(sample.flatten, key.item)
      losses.sum / batchSize.toFloat

    val batches = trainImages.chunk(Axis[TrainSample], numSamples / batchSize)
    val optimizer = GradientDescent(learningRate = learningRate)
    def trainBatch(trainKey: Random.Key, batch: Tensor3[TrainSample, Height, Width, Float32], params: Params, state: Unit): (Params, Unit) =
      val grads = grad(batchLoss(trainKey, batch))(params)
      val (newParams, newState) = optimizer.update(grads, params, state)
      (newParams, newState)

    val (jitDonate, jitStep, jitReclaim) = jitDonating(trainBatch)

    def trainEpoch(key: Random.Key, epoch: Int, params: Params, state: Unit): (Params, Unit) =
      jitReclaim(
        batches.zipWithIndex.foldLeft(jitDonate(params, state)):
          case ((batchParams, state), (batch, batchIndex)) =>
            jitStep(key.foldIn(batchIndex), batch, batchParams, state)
      )

    val initialParams = Params(encoderParams, decoderParams).map([T <: Tuple] => (n: Labels[T]) ?=> (t: Tensor[T, Float32]) => t *! 0.1f)
    val initState = optimizer.init(initialParams)

    val (trainedParams, _) = (0 until numEpochs).foldLeft(initialParams, initState):
      case ((params, state), epoch) =>
        timed(s"Evaluation $epoch/$numEpochs"):
          val lossValue = batchLoss(evalKey.foldIn(epoch), testImages)(params)
          println(s"Test loss in epoch $epoch: $lossValue")
        timed(s"Training $epoch/$numEpochs"):
          dimwit.gc()
          trainEpoch(trainKey.foldIn(epoch), epoch, params, state)

    /*
     * Evaluation
     */
    def plotImg[H, W](img2d: Tensor2[H, W, Float32]): Unit =
      import me.shadaj.scalapy.py
      val plt = py.module("matplotlib.pyplot")
      plt.imshow(toPyTensor(img2d), cmap = "gray")
      plt.show()

    /** Arranges the images as a grid with 8 images per row, i.e. one image of rows * Height x 8 * Width pixels. */
    def toImageGrid(images: Tensor2[Prime[Height] |*| Prime[Width], Height |*| Width, Float32]): Tensor2[Prime[Height] |*| Height, Prime[Width] |*| Width, Float32] =
      val columns = 8
      val numImages = images.shape(Axis[Prime[Height] |*| Prime[Width]])
      require(numImages % columns == 0, s"The number of images ($numImages) must be a multiple of $columns")
      images
        .unflatten(Axis[Prime[Height] |*| Prime[Width]], Shape(Axis[Prime[Height]] -> numImages / columns, Axis[Prime[Width]] -> columns))
        .unflatten(Axis[Height |*| Width], Shape(heightDim, widthDim))
        .flatten((Axis[Prime[Height]], Axis[Height]))
        .flatten((Axis[Prime[Width]], Axis[Width]))

    val vae = VariationalAutoencoder(trainedParams)

    /* Reconstructing images */
    val testBatch = testImages(Axis[TestSample].at(0 until 64))
    val reconstructKeys = reconstructKey.splitToTensor(Axis[TestSample] -> 64)
    val reconstructed = zipvmap(Axis[TestSample])(testBatch, reconstructKeys):
      case (sample, key) =>
        val (mean, logVar) = vae.encoder(sample.flatten)
        val latent = reparametrize(mean, logVar, key.item)
        vae.decoder(latent)
    .relabel(Axis[TestSample].as(Axis[Prime[Height] |*| Prime[Width]]))

    plotImg(toImageGrid(reconstructed))

    /* Sampling from the latent space */
    val stdNormal = Normal.standardNormal(Shape1(latentDim))
    val sampled = sampleKey.splitvmap(Axis[Prime[Height] |*| Prime[Width]] -> 64): key =>
      val z = stdNormal.sample(key)
      vae.decoder(z)

    plotImg(toImageGrid(sampled))
