package dimwit.stats

import dimwit.*
import dimwit.jax.Jax
import dimwit.random.Random
import dimwit.jax.Jax.scipy_stats as jstats

import me.shadaj.scalapy.py
import me.shadaj.scalapy.py.SeqConverters

import dimwit.python.PyBridge.{liftPyTensor0, liftPyTensor1}

class DistributionSuite extends DimwitTest:

  trait A derives Label
  trait Samples derives Label

  describe("Normal Distribution"):
    it("logProbs matches JAX"):
      val loc = Tensor(Shape(Axis[A] -> 3)).fromArray(Array(0.0f, 1.0f, -0.5f))
      val scale = Tensor(Shape(Axis[A] -> 3)).fromArray(Array(1.0f, 0.5f, 2.0f))
      val x = Tensor(Shape(Axis[A] -> 3)).fromArray(Array(0.5f, 1.5f, -1.0f))

      val dist = Normal(loc, scale)
      val scalaLogProbs = dist.elementWiseLogProb(x)
      val jaxLogProbs = liftPyTensor1(Axis[A], VType[Float32])(
        jstats.norm.logpdf(x.jaxValue, loc = loc.jaxValue, scale = scale.jaxValue)
      )
      scalaLogProbs.asFloat should approxEqual(jaxLogProbs)

    it("sample means approximates means"):
      val normal = Normal(
        Tensor(Shape(Axis[A] -> 2)).fromArray(Array(0.0f, 1.0f)),
        Tensor(Shape(Axis[A] -> 2)).fromArray(Array(1.0f, 0.5f))
      )
      val key = Random.Key(42)
      val samples = key.splitvmap(Axis[Samples] -> 10000)(k => normal.sample(k))
      val sampleMeans = samples.mean(Axis[Samples])
      val expectedMeans = normal.loc
      sampleMeans should approxEqual(expectedMeans, 0.2f)

  describe("TruncatedNormal Distribution"):
    it("logProbs matches JAX"):
      val loc = Tensor(Shape(Axis[A] -> 3)).fromArray(Array(0.0f, 1.0f, -0.5f))
      val scale = Tensor(Shape(Axis[A] -> 3)).fromArray(Array(1.0f, 0.5f, 2.0f))
      val x = Tensor(Shape(Axis[A] -> 3)).fromArray(Array(0.5f, 1.5f, -1.0f))

      val numStd = 2.0f
      val dist = TruncatedNormal.symmetric(loc, scale, numStd = numStd)
      val scalaLogProbs = dist.elementWiseLogProb(x)
      val low = (dist.loc - numStd *! scale)
      val high = (dist.loc + numStd *! scale)
      val a = (low - loc) / scale
      val b = (high - loc) / scale
      val jaxLogProbs = liftPyTensor1(Axis[A], VType[Float32])(
        jstats.truncnorm.logpdf(
          x.jaxValue,
          a = a.jaxValue,
          b = b.jaxValue,
          loc = loc.jaxValue,
          scale = scale.jaxValue
        )
      )
      scalaLogProbs.asFloat should approxEqual(jaxLogProbs)

    it("logProb is -inf outside [low, high]"):
      val loc = Tensor(Shape(Axis[A] -> 2)).fromArray(Array(0.0f, 0.0f))
      val scale = Tensor(Shape(Axis[A] -> 2)).fromArray(Array(1.0f, 1.0f))
      val low = Tensor(Shape(Axis[A] -> 2)).fromArray(Array(-1.0f, -1.0f))
      val high = Tensor(Shape(Axis[A] -> 2)).fromArray(Array(1.0f, 1.0f))
      val x = Tensor(Shape(Axis[A] -> 2)).fromArray(Array(-2.0f, 2.0f))

      val dist = TruncatedNormal(loc, scale, low, high)
      val logProbs = dist.elementWiseLogProb(x)
      logProbs.asFloat.toArray.foreach(v => v should be(Float.NegativeInfinity))

    it("sample means approximates means"):
      val loc = Tensor(Shape(Axis[A] -> 2)).fromArray(Array(0.0f, 1.0f))
      val scale = Tensor(Shape(Axis[A] -> 2)).fromArray(Array(1.0f, 0.5f))
      val dist = TruncatedNormal.symmetric(loc, scale, numStd = 2.0f)

      val key = Random.Key(42)
      val samples = key.splitvmap(Axis[Samples] -> 10000)(k => dist.sample(k))
      val sampleMeans = samples.mean(Axis[Samples])
      val expectedMeans = dist.loc
      sampleMeans should approxEqual(expectedMeans, 0.2f)

    it("samples strictly respect bounds"):
      val loc = Tensor(Shape(Axis[A] -> 2)).fromArray(Array(0.0f, 1.0f))
      val scale = Tensor(Shape(Axis[A] -> 2)).fromArray(Array(1.0f, 0.5f))
      // Use a tight boundary (e.g. 1 standard deviation) to heavily force truncation
      val dist = TruncatedNormal.symmetric(loc, scale, numStd = 1.0f)

      val key = Random.Key(42)
      val samples = key.splitvmap(Axis[Samples] -> 10000)(k => dist.sample(k))

      (samples.min(Axis[Samples]) >= dist.low).all.item shouldBe true
      (samples.max(Axis[Samples]) <= dist.high).all.item shouldBe true

  describe("Uniform Distribution"):
    it("logProbs matches JAX"):
      val low = Tensor(Shape(Axis[A] -> 3)).fromArray(Array(0.0f, -1.0f, 2.0f))
      val high = Tensor(Shape(Axis[A] -> 3)).fromArray(Array(1.0f, 1.0f, 5.0f))
      val x = Tensor(Shape(Axis[A] -> 3)).fromArray(Array(0.5f, 0.0f, 3.0f))

      val dist = Uniform(low, high)
      val scalaLogProbs = dist.elementWiseLogProb(x)
      val jaxLogProbs = liftPyTensor1(Axis[A], VType[Float32])(
        jstats.uniform.logpdf(x.jaxValue, loc = low.jaxValue, scale = (high - low).jaxValue)
      )
      scalaLogProbs.asFloat should approxEqual(jaxLogProbs)

    it("logProb is -inf outside [low, high]"):
      val low = Tensor(Shape(Axis[A] -> 2)).fromArray(Array(0.0f, 0.0f))
      val high = Tensor(Shape(Axis[A] -> 2)).fromArray(Array(1.0f, 1.0f))
      val x = Tensor(Shape(Axis[A] -> 2)).fromArray(Array(-0.5f, 1.5f))

      val dist = Uniform(low, high)
      val logProbs = dist.elementWiseLogProb(x)
      logProbs.asFloat.toArray.foreach(v => v should be(Float.NegativeInfinity))

    it("sample means approximates means"):
      val uniform = Uniform(
        Tensor(Shape(Axis[A] -> 2)).fromArray(Array(-1.0f, 0.0f)),
        Tensor(Shape(Axis[A] -> 2)).fromArray(Array(1.0f, 2.0f))
      )
      val key = Random.Key(42)
      val samples = key.splitvmap(Axis[Samples] -> 10000)(k => uniform.sample(k))
      val sampleMeans = samples.mean(Axis[Samples])
      val expectedMeans = (uniform.low + uniform.high) *! 0.5f
      sampleMeans should approxEqual(expectedMeans, 0.2f)

  describe("DiscreteUniform Distribution"):
    it("logProbs is -log(max - min) inside [min, max)"):
      val min = Tensor(Shape(Axis[A] -> 3)).fromArray(Array(0, -3, 2))
      val max = Tensor(Shape(Axis[A] -> 3)).fromArray(Array(4, 3, 10))
      val x = Tensor(Shape(Axis[A] -> 3)).fromArray(Array(1, 0, 9))

      val dist = DiscreteUniform(min, max)
      val scalaLogProbs = dist.elementWiseLogProb(x)
      val expectedLogProbs = Tensor(Shape(Axis[A] -> 3)).fromArray(
        Array(-math.log(4).toFloat, -math.log(6).toFloat, -math.log(8).toFloat)
      )
      scalaLogProbs.asFloat should approxEqual(expectedLogProbs)

    it("logProb is -inf outside [min, max)"):
      val min = Tensor(Shape(Axis[A] -> 2)).fromArray(Array(0, 0))
      val max = Tensor(Shape(Axis[A] -> 2)).fromArray(Array(4, 4))
      val x = Tensor(Shape(Axis[A] -> 2)).fromArray(Array(-1, 4))

      val dist = DiscreteUniform(min, max)
      val logProbs = dist.elementWiseLogProb(x)
      logProbs.asFloat.toArray.foreach(v => v should be(Float.NegativeInfinity))

    it("sample means approximates means"):
      val discreteUniform = DiscreteUniform(
        Tensor(Shape(Axis[A] -> 2)).fromArray(Array(-2, 0)),
        Tensor(Shape(Axis[A] -> 2)).fromArray(Array(3, 10))
      )
      val key = Random.Key(42)
      val samples = key.splitvmap(Axis[Samples] -> 10000)(k => discreteUniform.sample(k))
      val sampleMeans = samples.asFloat32.mean(Axis[Samples])
      // max is exclusive, so the mean is (min + max - 1) / 2
      val expectedMeans = Tensor(Shape(Axis[A] -> 2)).fromArray(Array(0.0f, 4.5f))
      sampleMeans should approxEqual(expectedMeans, 0.2f)

    it("samples strictly respect bounds"):
      val dist = DiscreteUniform(
        Tensor(Shape(Axis[A] -> 2)).fromArray(Array(-2, 0)),
        Tensor(Shape(Axis[A] -> 2)).fromArray(Array(3, 10))
      )
      val key = Random.Key(42)
      val samples = key.splitvmap(Axis[Samples] -> 10000)(k => dist.sample(k))

      (samples.min(Axis[Samples]) >= dist.min).all.item shouldBe true
      (samples.max(Axis[Samples]) < dist.max).all.item shouldBe true

  describe("Bernoulli"):
    it("logProbs matches JAX"):
      val probs = Tensor(Shape(Axis[A] -> 3)).fromArray(Array(0.3f, 0.5f, 0.8f))
      val x = Tensor(Shape(Axis[A] -> 3)).fromArray(Array(false, true, true))

      val dist = Bernoulli(Prob(probs))
      val scalaLogProbs = dist.elementWiseLogProb(x)
      val jaxLogProbs = liftPyTensor1(Axis[A], VType[Float32])(
        jstats.bernoulli.logpmf(x.jaxValue, p = probs.jaxValue)
      )
      scalaLogProbs.asFloat should approxEqual(jaxLogProbs)

    it("sample means approximates probabilities"):
      val bernoulli = Bernoulli(
        Prob(Tensor(Shape(Axis[A] -> 2)).fromArray(Array(0.3f, 0.7f)))
      )
      val key = Random.Key(42)
      val samples = key.splitvmap(Axis[Samples] -> 1000)(k => bernoulli.sample(k))
      val sampleMeans = samples.asFloat32.mean(Axis[Samples])
      val expectedMeans = bernoulli.probs.asFloat
      sampleMeans should approxEqual(expectedMeans, 0.1f)

  describe("Binomial"):
    it("logProbs matches JAX"):
      val n = Tensor0(10)
      val probs = Tensor(Shape(Axis[A] -> 3)).fromArray(Array(0.3f, 0.5f, 0.8f))
      val x = Tensor(Shape(Axis[A] -> 3)).fromArray(Array(3, 5, 8))

      val dist = Binomial.sharedTrials(n, Prob(probs))
      val scalaLogProbs = dist.elementWiseLogProb(x)
      val jaxLogProbs = liftPyTensor1(Axis[A], VType[Float32])(
        jstats.binom.logpmf(x.jaxValue, n = n.jaxValue, p = probs.jaxValue)
      )
      scalaLogProbs.asFloat should approxEqual(jaxLogProbs)

    it("logProb is -inf outside [0, n]"):
      val n = Tensor0(10)
      val probs = Tensor(Shape(Axis[A] -> 2)).fromArray(Array(0.3f, 0.5f))
      val x = Tensor(Shape(Axis[A] -> 2)).fromArray(Array(-1, 11))

      val dist = Binomial.sharedTrials(n, Prob(probs))
      val logProbs = dist.elementWiseLogProb(x)
      logProbs.asFloat.toArray.foreach(v => v should be(Float.NegativeInfinity))

    it("sample means approximates n*p"):
      val n = Tensor0(20)
      val binomial = Binomial.sharedTrials(
        n,
        Prob(Tensor(Shape(Axis[A] -> 2)).fromArray(Array(0.3f, 0.7f)))
      )
      val key = Random.Key(42)
      val samples = key.splitvmap(Axis[Samples] -> 10000)(k => binomial.sample(k))
      val sampleMeans = samples.asFloat32.mean(Axis[Samples])
      val expectedMeans = binomial.probs.asFloat *! n.item.toFloat
      sampleMeans should approxEqual(expectedMeans, 0.5f)

    it("reduces to Bernoulli when n=1"):
      val n = Tensor0(1)
      val probs = Tensor(Shape(Axis[A] -> 3)).fromArray(Array(0.2f, 0.5f, 0.9f))

      val binomial = Binomial.sharedTrials(n, Prob(probs))
      val key = Random.Key(123)
      val samples = key.splitvmap(Axis[Samples] -> 5000)(k => binomial.sample(k))
      val sampleMeans = samples.asFloat32.mean(Axis[Samples])
      sampleMeans should approxEqual(probs, 0.1f)

    it("handles edge cases p=0 and p=1"):
      val n = Tensor0(5)
      val probsEdge = Tensor(Shape(Axis[A] -> 2)).fromArray(Array(0.0f, 1.0f))

      val binomial = Binomial.sharedTrials(n, Prob(probsEdge))
      val key = Random.Key(456)
      val samples = key.splitvmap(Axis[Samples] -> 100)(k => binomial.sample(k))
      val sampleMeans = samples.asFloat32.mean(Axis[Samples])
      val expectedMeans = Tensor(Shape(Axis[A] -> 2)).fromArray(Array(0.0f, n.item.toFloat))
      sampleMeans should approxEqual(expectedMeans, 0.1f)

    it("logProbs matches JAX with a number of trials per element"):
      val n = Tensor(Shape(Axis[A] -> 3)).fromArray(Array(5, 10, 20))
      val probs = Tensor(Shape(Axis[A] -> 3)).fromArray(Array(0.3f, 0.5f, 0.8f))
      val x = Tensor(Shape(Axis[A] -> 3)).fromArray(Array(2, 5, 16))

      val dist = Binomial(n, Prob(probs))
      val scalaLogProbs = dist.elementWiseLogProb(x)
      val jaxLogProbs = liftPyTensor1(Axis[A], VType[Float32])(
        jstats.binom.logpmf(x.jaxValue, n = n.jaxValue, p = probs.jaxValue)
      )
      scalaLogProbs.asFloat should approxEqual(jaxLogProbs)

    it("sample means approximates n*p with a number of trials per element"):
      val n = Tensor(Shape(Axis[A] -> 2)).fromArray(Array(5, 40))
      val probs = Tensor(Shape(Axis[A] -> 2)).fromArray(Array(0.3f, 0.7f))
      val binomial = Binomial(n, Prob(probs))
      val key = Random.Key(42)
      val samples = key.splitvmap(Axis[Samples] -> 10000)(k => binomial.sample(k))
      val sampleMeans = samples.asFloat32.mean(Axis[Samples])
      sampleMeans should approxEqual(probs * n.asFloat32, 0.5f)

    it("sharedTrials is the same as a constant number of trials per element"):
      val probs = Prob(Tensor(Shape(Axis[A] -> 3)).fromArray(Array(0.2f, 0.5f, 0.9f)))
      val x = Tensor(Shape(Axis[A] -> 3)).fromArray(Array(1, 4, 6))
      val shared = Binomial.sharedTrials(Tensor0(7), probs)
      val perElement = Binomial(Tensor(Shape(Axis[A] -> 3)).fill(7), probs)
      shared.elementWiseLogProb(x).asFloat should approxEqual(perElement.elementWiseLogProb(x).asFloat)

    it("requires n and probs to have the same dimensions"):
      val n = Tensor(Shape(Axis[A] -> 2)).fill(10)
      val probs = Prob(Tensor(Shape(Axis[A] -> 3)).fill(0.5f))
      an[IllegalArgumentException] should be thrownBy Binomial(n, probs)

  describe("Cauchy"):
    it("logProbs matches JAX"):
      val loc = Tensor(Shape(Axis[A] -> 3)).fromArray(Array(0.0f, 1.0f, -0.5f))
      val scale = Tensor(Shape(Axis[A] -> 3)).fromArray(Array(1.0f, 0.5f, 2.0f))
      val x = Tensor(Shape(Axis[A] -> 3)).fromArray(Array(0.5f, 1.5f, -1.0f))

      val dist = Cauchy(loc, scale)
      val scalaLogProbs = dist.elementWiseLogProb(x)
      val jaxLogProbs = liftPyTensor1(Axis[A], VType[Float32])(
        jstats.cauchy.logpdf(x.jaxValue, loc = loc.jaxValue, scale = scale.jaxValue)
      )
      scalaLogProbs.asFloat should approxEqual(jaxLogProbs)

    it("sample medians approximates location"):
      val cauchy = Cauchy(
        Tensor(Shape(Axis[A] -> 2)).fromArray(Array(0.0f, 2.0f)),
        Tensor(Shape(Axis[A] -> 2)).fromArray(Array(1.0f, 0.5f))
      )
      val key = Random.Key(42)
      val samples = key.splitvmap(Axis[Samples] -> 50000)(k => cauchy.sample(k))
      val sampleMedian = samples.median(Axis[Samples])
      val expectedMedian = cauchy.loc
      sampleMedian should approxEqual(expectedMedian, 0.5f)

  describe("HalfCauchy"):
    it("logProbs matches scipy"):
      val scipy_stats = py.module("scipy.stats")
      val loc = Tensor(Shape(Axis[A] -> 3)).fromArray(Array(0.0f, 0.0f, 0.0f))
      val scale = Tensor(Shape(Axis[A] -> 3)).fromArray(Array(1.0f, 0.5f, 2.0f))
      val x = Tensor(Shape(Axis[A] -> 3)).fromArray(Array(0.5f, 1.0f, 0.8f))

      val dist = HalfCauchy(loc, scale)
      val scalaLogProbs = dist.elementWiseLogProb(x)
      val scipyLogProbs = liftPyTensor1(Axis[A], VType[Float32])(
        Jax.jnp.asarray(scipy_stats.halfcauchy.logpdf(x.jaxValue, loc = loc.jaxValue, scale = scale.jaxValue), dtype = Jax.jnp.float32)
      )
      scalaLogProbs.asFloat should approxEqual(scipyLogProbs)

    it("logProb is -inf for x < loc"):
      val loc = Tensor(Shape(Axis[A] -> 3)).fromArray(Array(1.0f, 1.0f, 1.0f))
      val scale = Tensor(Shape(Axis[A] -> 3)).fromArray(Array(1.0f, 1.0f, 1.0f))
      val x = Tensor(Shape(Axis[A] -> 3)).fromArray(Array(0.0f, 0.5f, 0.9f))

      val dist = HalfCauchy(loc, scale)
      val logProbs = dist.elementWiseLogProb(x)
      logProbs.asFloat.toArray.foreach(v => v should be(Float.NegativeInfinity))

    it("sample medians approximates location"):
      val halfCauchy = HalfCauchy(
        Tensor(Shape(Axis[A] -> 2)).fromArray(Array(0.0f, 0.0f)),
        Tensor(Shape(Axis[A] -> 2)).fromArray(Array(1.0f, 2.0f))
      )
      val key = Random.Key(42)
      val samples = key.splitvmap(Axis[Samples] -> 50000)(k => halfCauchy.sample(k))
      // All samples should be >= loc
      val minSample = samples.min(Axis[Samples])
      minSample.toArray.zip(halfCauchy.loc.toArray).foreach { (s, l) =>
        s should be >= l
      }
      // Median of HalfCauchy(0, scale) is scale
      val sampleMedian = samples.median(Axis[Samples])
      sampleMedian should approxEqual(halfCauchy.scale, 0.2f)

  describe("HalfNormal"):
    it("logProbs computed correctly"):
      val loc = Tensor(Shape(Axis[A] -> 3)).fromArray(Array(0.0f, 0.0f, 0.0f))
      val scale = Tensor(Shape(Axis[A] -> 3)).fromArray(Array(1.0f, 0.5f, 2.0f))
      val x = Tensor(Shape(Axis[A] -> 3)).fromArray(Array(0.5f, 1.0f, 0.8f))

      val dist = HalfNormal(loc, scale)
      val scalaLogProbs = dist.elementWiseLogProb(x)
      // Compute expected manually: log(2) + norm.logpdf for x >= loc
      val expectedLogProbs = liftPyTensor1(Axis[A], VType[Float32])(
        jstats.norm.logpdf(x.jaxValue, loc = loc.jaxValue, scale = scale.jaxValue)
      ) +! math.log(2.0).toFloat
      scalaLogProbs.asFloat should approxEqual(expectedLogProbs)

    it("logProb is -inf for x < loc"):
      val loc = Tensor(Shape(Axis[A] -> 3)).fromArray(Array(1.0f, 1.0f, 1.0f))
      val scale = Tensor(Shape(Axis[A] -> 3)).fromArray(Array(1.0f, 1.0f, 1.0f))
      val x = Tensor(Shape(Axis[A] -> 3)).fromArray(Array(0.0f, 0.5f, 0.9f))

      val dist = HalfNormal(loc, scale)
      val logProbs = dist.elementWiseLogProb(x)
      logProbs.asFloat.toArray.foreach(v => v should be(Float.NegativeInfinity))

    it("sample means approximates expected means"):
      val halfNormal = HalfNormal(
        Tensor(Shape(Axis[A] -> 2)).fromArray(Array(0.0f, 0.0f)),
        Tensor(Shape(Axis[A] -> 2)).fromArray(Array(1.0f, 2.0f))
      )
      val key = Random.Key(42)
      val samples = key.splitvmap(Axis[Samples] -> 10000)(k => halfNormal.sample(k))
      val sampleMeans = samples.mean(Axis[Samples])
      // Mean of half-normal is scale * sqrt(2/pi) + loc
      val sqrtTwoOverPi = math.sqrt(2.0 / math.Pi).toFloat
      val expectedMeans = halfNormal.scale *! sqrtTwoOverPi + halfNormal.loc
      sampleMeans should approxEqual(expectedMeans, 0.2f)

  describe("StudentT"):
    it("logProbs matches JAX"):
      val df = Tensor0(5.0f)
      val loc = Tensor(Shape(Axis[A] -> 3)).fromArray(Array(0.0f, 1.0f, -0.5f))
      val scale = Tensor(Shape(Axis[A] -> 3)).fromArray(Array(1.0f, 0.5f, 2.0f))
      val x = Tensor(Shape(Axis[A] -> 3)).fromArray(Array(0.5f, 1.5f, -1.0f))

      val dist = StudentT.sharedDf(df, loc, scale)
      val scalaLogProbs = dist.elementWiseLogProb(x)
      val jaxLogProbs = liftPyTensor1(Axis[A], VType[Float32])(
        jstats.t.logpdf(x.jaxValue, df = df.jaxValue, loc = loc.jaxValue, scale = scale.jaxValue)
      )
      scalaLogProbs.asFloat should approxEqual(jaxLogProbs)

    it("sample means approximates location"):
      val studentT = StudentT.sharedDf(
        df = Tensor0(5.0f),
        loc = Tensor(Shape(Axis[A] -> 2)).fromArray(Array(0.0f, 2.0f)),
        scale = Tensor(Shape(Axis[A] -> 2)).fromArray(Array(1.0f, 0.5f))
      )
      val key = Random.Key(42)
      val samples = key.splitvmap(Axis[Samples] -> 10000)(k => studentT.sample(k))
      val sampleMean = samples.mean(Axis[Samples])
      val expectedMean = studentT.loc
      sampleMean should approxEqual(expectedMean, 0.2f)

    it("logProbs matches JAX with degrees of freedom per element"):
      val df = Tensor(Shape(Axis[A] -> 3)).fromArray(Array(1.0f, 5.0f, 30.0f))
      val loc = Tensor(Shape(Axis[A] -> 3)).fromArray(Array(0.0f, 1.0f, -0.5f))
      val scale = Tensor(Shape(Axis[A] -> 3)).fromArray(Array(1.0f, 0.5f, 2.0f))
      val x = Tensor(Shape(Axis[A] -> 3)).fromArray(Array(0.5f, 1.5f, -1.0f))

      val dist = StudentT(df, loc, scale)
      val scalaLogProbs = dist.elementWiseLogProb(x)
      val jaxLogProbs = liftPyTensor1(Axis[A], VType[Float32])(
        jstats.t.logpdf(x.jaxValue, df = df.jaxValue, loc = loc.jaxValue, scale = scale.jaxValue)
      )
      scalaLogProbs.asFloat should approxEqual(jaxLogProbs)

    it("sample means approximates location with degrees of freedom per element"):
      val studentT = StudentT(
        df = Tensor(Shape(Axis[A] -> 2)).fromArray(Array(4.0f, 10.0f)),
        loc = Tensor(Shape(Axis[A] -> 2)).fromArray(Array(0.0f, 2.0f)),
        scale = Tensor(Shape(Axis[A] -> 2)).fromArray(Array(1.0f, 0.5f))
      )
      val key = Random.Key(42)
      val samples = key.splitvmap(Axis[Samples] -> 10000)(k => studentT.sample(k))
      samples.mean(Axis[Samples]) should approxEqual(studentT.loc, 0.2f)

    it("requires df, loc and scale to have the same dimensions"):
      val df = Tensor(Shape(Axis[A] -> 2)).fill(5.0f)
      val loc = Tensor(Shape(Axis[A] -> 3)).fill(0.0f)
      val scale = Tensor(Shape(Axis[A] -> 3)).fill(1.0f)
      an[IllegalArgumentException] should be thrownBy StudentT(df, loc, scale)

  describe("MVNormal"):
    it("logProb matches JAX"):
      val mean = Tensor(Shape(Axis[A] -> 3)).fromArray(Array(0.0f, 1.0f, 2.0f))
      val cov = Tensor(Shape(Axis[A] -> 3, Axis[Prime[A]] -> 3)).fromArray(
        Array(
          1.0f, 0.5f, 0.2f,
          0.5f, 2.0f, 0.3f,
          0.2f, 0.3f, 1.5f
        )
      )
      val x = Tensor(Shape(Axis[A] -> 3)).fromArray(Array(0.5f, 1.5f, 2.2f))

      val dist = MVNormal(mean, cov)
      val scalaLogProb = dist.logProb(x)
      val jaxLogProb = liftPyTensor0(VType[Float32])(
        jstats.multivariate_normal.logpdf(x.jaxValue, mean = mean.jaxValue, cov = cov.jaxValue)
      )
      scalaLogProb.asFloat should approxEqual(jaxLogProb)

    it("sample mean approximates mean"):
      val mean = Tensor(Shape(Axis[A] -> 2)).fromArray(Array(1.0f, 2.0f))
      val cov = Tensor(Shape(Axis[A] -> 2, Axis[Prime[A]] -> 2)).fromArray(
        Array(1.0f, 0.3f, 0.3f, 1.0f)
      )
      val mvNormal = MVNormal(mean, cov)
      val key = Random.Key(42)
      val samples = key.splitvmap(Axis[Samples] -> 10000)(k => mvNormal.sample(k))
      val sampleMean = samples.mean(Axis[Samples])
      val expectedMean = mvNormal.mean
      sampleMean should approxEqual(expectedMean, 0.2f)

  describe("Dirichlet"):
    it("logProb matches JAX"):
      val concentration = Tensor(Shape(Axis[A] -> 3)).fromArray(Array(2.0f, 3.0f, 5.0f))
      val x = Tensor(Shape(Axis[A] -> 3)).fromArray(Array(0.2f, 0.3f, 0.5f))

      val dist = Dirichlet(concentration)
      val scalaLogProb = dist.logProb(x)
      val jaxLogProb = liftPyTensor0(VType[Float32])(
        jstats.dirichlet.logpdf(x.jaxValue, alpha = concentration.jaxValue)
      )
      scalaLogProb.asFloat should approxEqual(jaxLogProb)

    it("logProb is -inf off the simplex"):
      val concentration = Tensor(Shape(Axis[A] -> 3)).fromArray(Array(2.0f, 3.0f, 5.0f))
      val x = Tensor(Shape(Axis[A] -> 3)).fromArray(Array(0.5f, 0.6f, 0.2f)) // sums to 1.3

      val dist = Dirichlet(concentration)
      dist.logProb(x).asFloat.item should be(Float.NegativeInfinity)

    it("sample mean approximates expected mean"):
      val concentration = Tensor(Shape(Axis[A] -> 3)).fromArray(Array(2.0f, 5.0f, 3.0f))
      val dirichlet = Dirichlet(concentration)
      val key = Random.Key(42)
      val samples = key.splitvmap(Axis[Samples] -> 10000)(k => dirichlet.sample(k))
      val sampleMean = samples.mean(Axis[Samples])
      // Expected mean for Dirichlet is concentration / sum(concentration)
      // For [2.0, 5.0, 3.0], sum=10.0, so expected is [0.2, 0.5, 0.3]
      val expectedMean = Tensor(Shape(Axis[A] -> 3)).fromArray(Array(0.2f, 0.5f, 0.3f))
      sampleMean should approxEqual(expectedMean, 0.2f)

  describe("Multinomial"):
    it("logProb matches JAX"):
      val probsFloat = Tensor(Shape(Axis[A] -> 4)).fromArray(Array(0.1f, 0.2f, 0.3f, 0.4f))
      val probs = Prob(probsFloat)
      val x = Tensor(Shape(Axis[A] -> 4)).fromArray(Array(2, 1, 3, 4))
      val n = Tensor0(10)

      val dist = Multinomial[A](n, probs)
      val scalaLogProb = dist.logProb(x)
      val jaxLogProb = liftPyTensor0(VType[Float32])(
        jstats.multinomial.logpmf(x.jaxValue, n = n.jaxValue, p = probs.jaxValue)
      )
      scalaLogProb.asFloat should approxEqual(jaxLogProb)

    it("logProb is -inf for counts that do not sum to n"):
      val probs = Prob(Tensor(Shape(Axis[A] -> 3)).fromArray(Array(0.2f, 0.5f, 0.3f)))
      val x = Tensor(Shape(Axis[A] -> 3)).fromArray(Array(1, 1, 1))

      val dist = Multinomial[A](Tensor0(5), probs)
      dist.logProb(x).asFloat.item should be(Float.NegativeInfinity)

    it("sample mean approximates expected counts"):
      val probsFloat = Tensor(Shape(Axis[A] -> 3)).fromArray(Array(0.2f, 0.5f, 0.3f))
      val probs = Prob(probsFloat)
      val n = Tensor0(100)
      val multinomial = Multinomial[A](n, probs)
      val key = Random.Key(42)
      val samples = key.splitvmap(Axis[Samples] -> 10000)(k => multinomial.sample(k))
      val sampleMean = samples.asFloat32.mean(Axis[Samples])
      // Expected mean counts are n * probs
      val expectedMean = multinomial.probs.asFloat *! n.item.toFloat
      sampleMean should approxEqual(expectedMean, 2.0f)

  describe("Categorical"):
    it("logProb matches expected value"):
      val probs = Prob(Tensor(Shape(Axis[A] -> 4)).fromArray(Array(0.1f, 0.2f, 0.3f, 0.4f)))
      val x = Tensor0(2)

      val dist = Categorical(probs)
      val scalaLogProb = dist.logProb(x)
      val expectedLogProb = Tensor0(math.log(0.3f).toFloat)
      scalaLogProb.asFloat should approxEqual(expectedLogProb)

    it("logProb is -inf outside 0..K-1"):
      val probs = Prob(Tensor(Shape(Axis[A] -> 4)).fromArray(Array(0.1f, 0.2f, 0.3f, 0.4f)))

      val dist = Categorical(probs)
      // JAX would clamp 4 to the last index and wrap -1 around to it, giving log(0.4)
      dist.logProb(Tensor0(4)).asFloat.item should be(Float.NegativeInfinity)
      dist.logProb(Tensor0(-1)).asFloat.item should be(Float.NegativeInfinity)

    it("sample distribution matches probabilities"):
      val probs = Prob(Tensor(Shape(Axis[A] -> 4)).fromArray(Array(0.1f, 0.2f, 0.3f, 0.4f)))
      val categorical = Categorical(probs)
      val key = Random.Key(42)
      val numSamples = 10000
      val samples = key.splitvmap(Axis[Samples] -> numSamples)(k => categorical.sample(k))
      val counts = liftPyTensor1(Axis[A], VType[Float32])(
        Jax.jnp.bincount(samples.jaxValue, minlength = 4).astype(Jax.jnp.float32)
      )
      val frequencies = counts *! (1.0f / numSamples.toFloat)
      frequencies should approxEqual(probs.asFloat32, 0.02f)

  describe("Beta"):
    it("logProbs matches JAX"):
      val alpha = Tensor(Shape(Axis[A] -> 3)).fromArray(Array(0.5f, 2.0f, 5.0f))
      val beta = Tensor(Shape(Axis[A] -> 3)).fromArray(Array(0.5f, 2.0f, 1.0f))
      val x = Tensor(Shape(Axis[A] -> 3)).fromArray(Array(0.3f, 0.5f, 0.8f))

      val dist = Beta(alpha, beta)
      val scalaLogProbs = dist.elementWiseLogProb(x)
      val jaxLogProbs = liftPyTensor1(Axis[A], VType[Float32])(
        jstats.beta.logpdf(x.jaxValue, a = alpha.jaxValue, b = beta.jaxValue)
      )
      scalaLogProbs.asFloat should approxEqual(jaxLogProbs)

    it("logProb is -inf outside [0, 1]"):
      val alpha = Tensor(Shape(Axis[A] -> 2)).fromArray(Array(2.0f, 2.0f))
      val beta = Tensor(Shape(Axis[A] -> 2)).fromArray(Array(2.0f, 2.0f))
      val x = Tensor(Shape(Axis[A] -> 2)).fromArray(Array(-0.5f, 1.5f))

      val dist = Beta(alpha, beta)
      val logProbs = dist.elementWiseLogProb(x)
      logProbs.asFloat.toArray.foreach(v => v should be(Float.NegativeInfinity))

    it("sample means approximates expected means"):
      val betaDist = Beta(
        Tensor(Shape(Axis[A] -> 2)).fromArray(Array(2.0f, 5.0f)),
        Tensor(Shape(Axis[A] -> 2)).fromArray(Array(5.0f, 2.0f))
      )
      val key = Random.Key(42)
      val samples = key.splitvmap(Axis[Samples] -> 10000)(k => betaDist.sample(k))
      val sampleMeans = samples.mean(Axis[Samples])
      // Mean of Beta distribution is alpha / (alpha + beta)
      val expectedMeans = betaDist.alpha / (betaDist.alpha + betaDist.beta)
      sampleMeans should approxEqual(expectedMeans, 0.02f)

  describe("Exponential"):
    it("logProbs matches JAX"):
      val rate = Tensor(Shape(Axis[A] -> 3)).fromArray(Array(0.5f, 1.0f, 2.0f))
      val x = Tensor(Shape(Axis[A] -> 3)).fromArray(Array(0.5f, 1.0f, 0.3f))

      val dist = Exponential(rate)
      val scalaLogProbs = dist.elementWiseLogProb(x)
      val scale = Tensor(Shape(Axis[A] -> 3)).fromArray(Array(2.0f, 1.0f, 0.5f))
      val jaxLogProbs = liftPyTensor1(Axis[A], VType[Float32])(
        jstats.expon.logpdf(x.jaxValue, scale = scale.jaxValue)
      )
      scalaLogProbs.asFloat should approxEqual(jaxLogProbs)

    it("logProb is -inf for x < 0"):
      val rate = Tensor(Shape(Axis[A] -> 2)).fromArray(Array(0.5f, 2.0f))
      val x = Tensor(Shape(Axis[A] -> 2)).fromArray(Array(-1.0f, -0.1f))

      val dist = Exponential(rate)
      val logProbs = dist.elementWiseLogProb(x)
      logProbs.asFloat.toArray.foreach(v => v should be(Float.NegativeInfinity))

    it("sample means approximates 1/rate"):
      val exponential = Exponential(
        Tensor(Shape(Axis[A] -> 2)).fromArray(Array(0.5f, 2.0f))
      )
      val key = Random.Key(42)
      val samples = key.splitvmap(Axis[Samples] -> 10000)(k => exponential.sample(k))
      val sampleMeans = samples.mean(Axis[Samples])
      // Mean of Exponential(rate) is 1/rate
      val expectedMeans = Tensor(Shape(Axis[A] -> 2)).fromArray(Array(2.0f, 0.5f))
      sampleMeans should approxEqual(expectedMeans, 0.1f)

  describe("Gamma"):
    it("logProbs matches JAX"):
      val concentration = Tensor(Shape(Axis[A] -> 3)).fromArray(Array(0.5f, 2.0f, 5.0f))
      val rate = Tensor(Shape(Axis[A] -> 3)).fromArray(Array(1.0f, 0.5f, 4.0f))
      val x = Tensor(Shape(Axis[A] -> 3)).fromArray(Array(0.3f, 2.5f, 1.2f))

      val dist = Gamma(concentration, rate)
      val scalaLogProbs = dist.elementWiseLogProb(x)
      val scale = Tensor(Shape(Axis[A] -> 3)).fromArray(Array(1.0f, 2.0f, 0.25f))
      val jaxLogProbs = liftPyTensor1(Axis[A], VType[Float32])(
        jstats.gamma.logpdf(x.jaxValue, a = concentration.jaxValue, scale = scale.jaxValue)
      )
      scalaLogProbs.asFloat should approxEqual(jaxLogProbs)

    it("fromScale is the same as the rate parameterisation"):
      val concentration = Tensor(Shape(Axis[A] -> 2)).fromArray(Array(2.0f, 3.0f))
      val scale = Tensor(Shape(Axis[A] -> 2)).fromArray(Array(2.0f, 0.5f))
      val rate = Tensor(Shape(Axis[A] -> 2)).fromArray(Array(0.5f, 2.0f))
      val x = Tensor(Shape(Axis[A] -> 2)).fromArray(Array(1.0f, 1.5f))

      Gamma.fromScale(concentration, scale).elementWiseLogProb(x).asFloat should approxEqual(Gamma(concentration, rate).elementWiseLogProb(x).asFloat)

    it("Gamma(1, rate) is Exponential(rate)"):
      val rate = Tensor(Shape(Axis[A] -> 2)).fromArray(Array(0.5f, 2.0f))
      val x = Tensor(Shape(Axis[A] -> 2)).fromArray(Array(0.7f, 1.3f))
      val gamma = Gamma(Tensor.like(rate).fill(1.0f), rate)

      gamma.elementWiseLogProb(x).asFloat should approxEqual(Exponential(rate).elementWiseLogProb(x).asFloat)

    it("logProb is -inf for x < 0"):
      val concentration = Tensor(Shape(Axis[A] -> 2)).fromArray(Array(2.0f, 3.0f))
      val rate = Tensor(Shape(Axis[A] -> 2)).fromArray(Array(1.0f, 2.0f))
      val x = Tensor(Shape(Axis[A] -> 2)).fromArray(Array(-1.0f, -0.1f))

      val dist = Gamma(concentration, rate)
      val logProbs = dist.elementWiseLogProb(x)
      logProbs.asFloat.toArray.foreach(v => v should be(Float.NegativeInfinity))

    it("sample means approximates concentration / rate"):
      val gamma = Gamma(
        Tensor(Shape(Axis[A] -> 2)).fromArray(Array(2.0f, 9.0f)),
        Tensor(Shape(Axis[A] -> 2)).fromArray(Array(4.0f, 3.0f))
      )
      val key = Random.Key(42)
      val samples = key.splitvmap(Axis[Samples] -> 10000)(k => gamma.sample(k))
      val sampleMeans = samples.mean(Axis[Samples])
      val expectedMeans = gamma.concentration / gamma.rate
      sampleMeans should approxEqual(expectedMeans, 0.1f)

    it("works with scalar parameters"):
      val gamma = Gamma(Tensor0(2.0f), Tensor0(4.0f))
      val key = Random.Key(7)
      val samples = key.splitvmap(Axis[Samples] -> 10000)(k => gamma.sample(k))
      samples.mean.item shouldBe 0.5f +- 0.05f
      val jaxLogProb = liftPyTensor0(VType[Float32])(jstats.gamma.logpdf(1.0f, a = 2.0f, scale = 0.25f))
      gamma.logProb(Tensor0(1.0f)).asFloat should approxEqual(jaxLogProb)

  describe("Poisson"):
    it("logProbs matches JAX"):
      val rate = Tensor(Shape(Axis[A] -> 3)).fromArray(Array(1.0f, 3.0f, 10.0f))
      val x = Tensor(Shape(Axis[A] -> 3)).fromArray(Array(1, 2, 8))

      val dist = Poisson(rate)
      val scalaLogProbs = dist.elementWiseLogProb(x)
      val jaxLogProbs = liftPyTensor1(Axis[A], VType[Float32])(
        jstats.poisson.logpmf(x.jaxValue, mu = rate.jaxValue)
      )
      scalaLogProbs.asFloat should approxEqual(jaxLogProbs)

    it("logProb is -inf for x < 0"):
      val rate = Tensor(Shape(Axis[A] -> 2)).fromArray(Array(1.0f, 3.0f))
      val x = Tensor(Shape(Axis[A] -> 2)).fromArray(Array(-1, -2))

      val dist = Poisson(rate)
      val logProbs = dist.elementWiseLogProb(x)
      logProbs.asFloat.toArray.foreach(v => v should be(Float.NegativeInfinity))

    it("sample means approximates rate"):
      val poisson = Poisson(
        Tensor(Shape(Axis[A] -> 2)).fromArray(Array(1.0f, 5.0f))
      )
      val key = Random.Key(42)
      val samples = key.splitvmap(Axis[Samples] -> 10000)(k => poisson.sample(k))
      val sampleMeans = samples.asFloat32.mean(Axis[Samples])
      // Mean of Poisson(lambda) is lambda
      val expectedMeans = poisson.rate.asFloat32
      sampleMeans should approxEqual(expectedMeans, 0.2f)

  describe("Float16 parameters"):
    def f16(values: Float*): Tensor1[A, Float16] = Tensor1(Axis[A]).fromArray(values.toArray).asType(VType[Float16])
    val key = Random.Key(0)
    val loc = f16(0.0f, 1.0f)
    val scale = f16(1.0f, 0.5f)
    val x = f16(0.5f, 1.5f)

    def checkTypes(name: String, dist: Distribution[Tuple1[A], Float16], x: Tensor1[A, Float16]): Unit =
      it(s"$name samples Float16 and returns Float32 log probabilities"):
        dist.sample(key).dtype shouldBe DType.Float16
        dist.logProb(x).dtype shouldBe DType.Float32

    checkTypes("Normal", Normal(loc, scale), x)
    checkTypes("Uniform", Uniform(loc, f16(2.0f, 3.0f)), x)
    checkTypes("Cauchy", Cauchy(loc, scale), x)
    checkTypes("HalfCauchy", HalfCauchy(loc, scale), x)
    checkTypes("HalfNormal", HalfNormal(loc, scale), x)
    checkTypes("StudentT", StudentT.sharedDf(Tensor0(3.0f).asType(VType[Float16]), loc, scale), x)
    checkTypes("Beta", Beta(f16(2.0f, 3.0f), f16(2.0f, 1.0f)), f16(0.3f, 0.6f))
    checkTypes("Exponential", Exponential(f16(1.0f, 2.0f)), x)
    checkTypes("Gamma", Gamma(f16(2.0f, 3.0f), f16(1.0f, 2.0f)), x)
    checkTypes("Dirichlet", Dirichlet(f16(1.0f, 2.0f)), f16(0.3f, 0.7f))

    it("TruncatedNormal samples Float16"):
      TruncatedNormal.symmetric(loc, scale).sample(key).dtype shouldBe DType.Float16

    it("Poisson with a Float16 rate returns Float32 log probabilities"):
      val poisson = Poisson(f16(1.0f, 2.0f), VType[Int32])
      poisson.logProb(Tensor1(Axis[A]).fromArray(Array(1, 2))).dtype shouldBe DType.Float32
