package dimwit.tensor

import dimwit.jax.Jax
import dimwit.tensor.DType.Int32
import dimwit.tensor.ValueTypeClasses.IsIndex

/** The value type Idx[L] of positions along the axis with label `L`.
  * This is used to distinguish plain int32 from indices. It also stores the axis to
  * which this index applies. Thus it allows for type level checks.
  */
sealed trait Idx[L]

object Idx:

  /* An index is currently only defined for Int#2 */
  given isIndex[L]: IsIndex[Idx[L]] with
    def dtype: DType = DType.Int32

  /* The scala type of an index is a Scala Int */
  given hasScalar[L]: HasScalar[Idx[L], Int] with
    def readFlat(jv: Jax.PyDynamic): Array[Int] = ArrayReader.readIntArray(jv)
    def classTag: scala.reflect.ClassTag[Int] = scala.reflect.ClassTag.Int

  /** Create an Index for the given axis */
  def apply[L](axis: Axis[L])(index: Int): Tensor0[Idx[L]] =
    Tensor(Jax.jnp.array(index, dtype = Jax.jnp.int32))

  /** Interprets the integers of `t` as positions along the axis `L`. */
  def fromInt32[T <: Tuple: Labels, L](axis: Axis[L])(t: Tensor[T, Int32]): Tensor[T, Idx[L]] =
    t.asType(VType[Idx[L]])
