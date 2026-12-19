package dimwit.conversions

import dimwit.tensor.*

import scala.NamedTuple.AnyNamedTuple
import scala.NamedTuple.NamedTuple
import scala.collection.immutable.ArraySeq
import scala.quoted.*

/* Conversion from tensors to rows of named tuples. Each row has one column
 * per axis, named after the axis label, followed by the value.
 * There is one row per position of the tensor, in
 * row-major order (the last axis changes fastest). For `t: Tensor2[City, Day, Float32]`:
 *
 *   t.toRows  // IndexedSeq[(City: Int, Day: Int, value: Float)]
 *
 * An axis column holds the positions 0 until the extent of the axis.
 *
 *
 * Several tensors with the same axes can be organized as a named tuple and converted
 * to one value column per tensor. For `height: Tensor1[Person, Float32]` and `weight: Tensor1[Person, Float32]`:
 *
 *   (height = height, weight = weight).toRows  // IndexedSeq[(Person: Int, height: Float, weight: Float)]
 */

extension [T <: Tuple, V](t: Tensor[T, V])

  /** The elements of the tensor as rows `(<axis>: Int, ..., value: X)`, where `X` is the Scala type of the values,
    * e.g. `Float` for `Float32`. The same as `(value = t).toRows`.
    * The field names are derived from the label types as for `Label`, e.g. `A'` for `Prime[A]` and `A*B` for `A |*| B`.
    * Not available inside `jit`, as the values of a traced tensor are unknown.
    */
  transparent inline def toRows: IndexedSeq[AnyNamedTuple] = (value = t).toRows

extension [N <: Tuple, Ts <: Tuple](tensors: NamedTuple[N, Ts])

  /** The elements of a record of tensors with the same axes, given as a named tuple, as rows
    * `(<axis>: Int, ..., <name>: X, ...)`: one row per position, with one value column per tensor, named as in the
    * named tuple, e.g. `(height = height, weight = weight).toRows` gives `IndexedSeq[(Person: Int, height: Float, weight: Float)]`.
    * The tensors must have the same axes in the same order (checked at compile time) and the same extents (checked at
    * runtime); their value types may differ. Not available inside `jit`, as the values of a traced tensor are unknown.
    */
  transparent inline def toRows: IndexedSeq[AnyNamedTuple] = ${ RowConversions.toRowsMacro[N, Ts]('tensors) }

object RowConversions:

  /** Reads the values of the tensors, which must have the same shape, and builds the rows as plain tuples: the position
    * along each axis, then the value of each tensor. `names` are the names of the tensors, for error messages.
    */
  private def rows(tensors: Seq[Tensor[?, ?]], evs: Seq[HasScalar[?, ?]], names: Seq[String]): IndexedSeq[Tuple] =
    tensors.foreach(t => require(!t.isTracer, "Cannot convert a JAX Tracer to rows."))
    val shape = tensors.head.shape
    for (t, name) <- tensors.zip(names).tail do
      require(t.shape == shape, s"All tensors must have the same shape, but ${names.head} has $shape and $name has ${t.shape}")

    // unsafeWrapArray picks the ArraySeq for the runtime class of the array, e.g. ofFloat for Array[Float]
    val columns: Seq[IndexedSeq[Any]] = tensors.zip(evs).map: (t, ev) =>
      ArraySeq.unsafeWrapArray(ev.asInstanceOf[HasScalar[Any, Any]].readFlat(t.jaxValue))

    // In row-major order, the position along an axis advances every `stride` rows
    val extents = shape.dimensions
    val strides = extents.scanRight(1)(_ * _).tail
    IndexedSeq.tabulate(shape.size): i =>
      val position = extents.zip(strides).map((extent, stride) => (i / stride) % extent)
      Tuple.fromArray((position ++ columns.map(_(i))).toArray[Any])

  /** `(name = tensor, ...).toRows`: calls `rows` and gives the result the named tuple type
    * `(<axis>: Int, ..., <name>: X, ...)`, which only a macro can derive from the label types.
    */
  def toRowsMacro[N <: Tuple: Type, Ts <: Tuple: Type](
      tensors: Expr[NamedTuple[N, Ts]]
  )(using Quotes): Expr[IndexedSeq[AnyNamedTuple]] =
    import quotes.reflect.*
    import NamedTupleTypes.*

    // 1. The names and types of the tensors
    val names = fieldNames(
      TypeRepr.of[N],
      "The tensors must be given as a named tuple, whose names become the value columns, e.g. (x = xs, y = ys).toRows."
    )
    if names.isEmpty then report.errorAndAbort("toRows needs at least one tensor, e.g. (x = xs, y = ys).toRows.")
    val tensorSymbol = TypeRepr.of[Tensor[EmptyTuple, Any]].typeSymbol
    val (shapes, valueTypes) = names.zip(tupleElements(TypeRepr.of[Ts])).map { (name, tpe) =>
      tpe.widen.baseType(tensorSymbol) match
        case AppliedType(_, List(shape, v)) => (shape, v)
        case _                              => report.errorAndAbort(s"$name must be a tensor, but it is a ${tpe.show}.")
    }.unzip

    // 2. All tensors must have the same axes
    def axisNames(shape: TypeRepr): List[String] = tupleElements(shape).map(labelName)
    for (name, shape) <- names.zip(shapes) if !(shape =:= shapes.head) do
      def show(shape: TypeRepr) = axisNames(shape).mkString("(", ", ", ")")
      report.errorAndAbort(
        s"All tensors must have the same axes in the same order, but ${names.head} has ${show(shapes.head)} and $name has ${show(shape)}."
      )

    // 3. The Scala type of the values of each tensor, and the HasScalar to read them
    val (scalarTypes, evs) = names.zip(valueTypes).map { (name, valueType) =>
      valueType.asType match
        case '[v] =>
          Expr.summon[HasScalar[v, ?]] match
            case Some('{ $ev: HasScalar[`v`, x] }) => (TypeRepr.of[x], ev)
            case _                                 => report.errorAndAbort(s"The values of the tensor $name of type ${valueType.show} cannot be read into Scala.")
    }.unzip

    // 4. The type of the rows: the axis columns, then the value columns
    val axes = axisNames(shapes.head)
    val columnNames = axes ++ names
    val duplicates = columnNames.diff(columnNames.distinct).distinct
    if duplicates.nonEmpty then
      report.errorAndAbort(
        s"The column names of the rows must be distinct, but ${duplicates.mkString(", ")} occurs more than once in (${columnNames.mkString(", ")})."
      )
    val columnTypes = axes.map(_ => TypeRepr.of[Int]) ++ scalarTypes

    (namesType(columnNames).asType, tupleType(columnTypes).asType) match
      case ('[type n <: Tuple; n], '[type x <: Tuple; x]) =>
        '{
          val tensorSeq = $tensors.asInstanceOf[Product].productIterator.map(_.asInstanceOf[Tensor[?, ?]]).toSeq
          RowConversions.rows(tensorSeq, ${ Expr.ofSeq(evs) }, ${ Expr(names) }).asInstanceOf[IndexedSeq[NamedTuple[n, x]]]
        }
      case _ => report.errorAndAbort("Unexpected types of the row columns.")
