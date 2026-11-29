package dimwit.stats

import dimwit.DType.Float32
import dimwit.*
import dimwit.jax.Jax
import dimwit.python.PyBridge.liftPyTensor

/** Distribution over a single random variable.
  * Note that most distributions are
  * directly implemented as IndependentDistributions, for which
  * Univariate is a special case with EventShape = EmptyTuple.
  * so this is only used for special cases like Categorical.
  */
type UnivariateDistribution[V] = Distribution[EmptyTuple, V]

/** Distribution over the positions along the axis `L`, with the probability of each position given by `probs`. */
class Categorical[L: Label](val probs: Tensor1[L, Prob]) extends UnivariateDistribution[Idx[L]]:

  private val logProbs: Tensor1[L, LogProb] = probs.log

  override def logProb(x: Tensor0[Idx[L]]): Tensor0[LogProb] =
    val i = x.asInt32
    val indexed: Tensor0[LogProb] = liftPyTensor(logProbs.jaxValue.__getitem__(i.jaxValue))
    val inRange = (i >= Tensor0(0)) and (i < Tensor0(probs.shape.dimensions(0)))
    where(inRange, indexed, LogProb(Tensor0(Float.NegativeInfinity)))

  override def sample(key: Key): Tensor0[Idx[L]] =
    liftPyTensor(Jax.jrandom.categorical(key.jaxKey, logProbs.jaxValue))

object Categorical:
  def apply[L: Label](probs: Tensor1[L, Prob]): Categorical[L] = new Categorical(probs)
  def fromFloat[L: Label](probs: Tensor1[L, Float32]): Categorical[L] = new Categorical(Prob(probs))
