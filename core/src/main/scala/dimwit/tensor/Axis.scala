package dimwit.tensor

import dimwit.tensor.DType.Int32
import dimwit.|*|

import ShapeTypeHelpers.AxisIndex

import scala.annotation.targetName

/** Instances of this class represent an axis in a tensor with a specific label `L`.
  * Axis objects are used whenever an axis needs to be selected at the value level,
  * such as when indexing into a tensor or defining the shape of a tensor.
  *
  * Positions given as tensors use the index type. Whenever they are Scala literals
  * (plain number, range, ...) they are plain integers
  */
final class Axis[L: Label]:
  def extent(size: Int): AxisExtent[L] = AxisExtent(this, size)
  def ->(size: Int): AxisExtent[L] = this.extent(size)
  def at(index: Int): AxisAtIndex[L] = AxisAtIndex(this, index)
  def at(index: Tensor0[Int32]): AxisAtTensorIndex[L] = AxisAtTensorIndex(this, index)
  @targetName("atIdx")
  def at(index: Tensor0[Idx[L]]): AxisAtTensorIndex[L] = AxisAtTensorIndex(this, index.asType(VType[Int32]))
  @targetName("atIdxIndices")
  def at[L2](indices: Tensor1[L2, Idx[L]]): AxisAtTensorIndices[L, L2] = AxisAtTensorIndices(this, indices)

  def at(range: Range): AxisAtRange[L] = AxisAtRange(this, range)
  def at(indices: Seq[Int]): AxisAtIndices[L] = AxisAtIndices(this, indices)
  def at(start: Int, windowSize: Int): AxisAtWindow[L] = AxisAtWindow(this, start, windowSize)
  def at(start: Tensor0[Int32], windowSize: Int): AxisAtWindow[L] = AxisAtWindow(this, start, windowSize)

  /** Window of `windowSize` positions starting at a position along this axis. */
  @targetName("atIdxWindow")
  def at(start: Tensor0[Idx[L]], windowSize: Int): AxisAtWindow[L] = AxisAtWindow(this, start.asType(VType[Int32]), windowSize)
  def at[I <: NonEmptyTuple](indices: I): AxisAtTupleIndices[L, I] = AxisAtTupleIndices(this, indices)
  def as[U](newAxis: Axis[U]): (Axis[L], Axis[U]) = (this, newAxis)

/** Represents the extent of an axis, which is a combination of an Axis and its size. */
case class AxisExtent[L: Label](axis: Axis[L], size: Int):

  /** Combines this AxisExtent with another AxisExtent to create a new AxisExtent that represents the combined axes and their sizes.
    *
    * @param other The other AxisExtent to combine with this one.
    * @return A new AxisExtent representing the combined axes and their sizes.
    */
  def *[L2: Label](other: AxisExtent[L2]): AxisExtent[L |*| L2] =
    AxisExtent(Axis[L |*| L2], size * other.size)

/** The position of an element in all axes of `T`, as passed to `fromFunction`: `idx(Axis[A])` is its position along A.
  * It lives on the Scala side; for positions held in a tensor see [[Idx]].
  */
class ElementIndex[T <: Tuple](private[dimwit] val coordInts: IndexedSeq[Int]):
  def apply[L](axis: Axis[L])(using ev: AxisIndex[T, L]): Int =
    coordInts(ev.index)

/** Trait hierarchy to represent different ways to select an axis in a tensor, such as by index, range, or specific indices.
  */
sealed trait AxisSelector[L]:
  def axis: Axis[L]

/** Represent an axis selection by a single index.
  */
case class AxisAtIndex[L](axis: Axis[L], index: Int) extends AxisSelector[L]

/** Represent an axis selection by a range of indices. */
case class AxisAtRange[L](axis: Axis[L], range: Range) extends AxisSelector[L]

/** Represent an axis selection by a sequence of specific indices. */
case class AxisAtIndices[L](axis: Axis[L], indices: Seq[Int]) extends AxisSelector[L]

/* Represent an axis selection by a tensor containing indices. This allows for dynamic indexing based on the contents of the tensor. */
case class AxisAtTensorIndex[L](axis: Axis[L], index: Tensor0[Int32]) extends AxisSelector[L]

/* Represent an axis selection by a vector of positions along the axis. The selected axis is replaced by the axis of the vector. */
case class AxisAtTensorIndices[L, L2](axis: Axis[L], indices: Tensor1[L2, Idx[L]]) extends AxisSelector[L]

/** Represent an axis selection by a window of `windowSize` consecutive indices from `start`.
  * The start may be a tensor, also a traced one (e.g. a loop index under `jit`); the size is static.
  * A window with an `Int` start must fit the axis. With a tensor start, which cannot be checked,
  * the start is clamped so that the window fits, as in `jax.lax.dynamic_slice`.
  */
case class AxisAtWindow[L](axis: Axis[L], start: Int | Tensor0[Int32], windowSize: Int) extends AxisSelector[L]

/* Represent an axis selection by a tuple containing indices. */
case class AxisAtTupleIndices[L, I <: NonEmptyTuple](axis: Axis[L], indices: I) extends AxisSelector[L]
