package dimwit.conversions

import dimwit.tensor.*
import dimwit.tensor.DType.*

import scala.NamedTuple.AnyNamedTuple
import scala.NamedTuple.NamedTuple
import scala.quoted.*

/* Conversion from rows to columns. It converts from a Seq of named tuples (e.g. read from a CSV
 * file), to a record of tensors. The rows are stacked along a new axis, and each column
 * becomes a vector along it, named as the column:
 *
 *   val people: IndexedSeq[(height: Float, weight: Float, age: Int)] = ...
 *   people.toColumns(Axis[Person])
 *   // (height: Tensor1[Person, Float32], weight: Tensor1[Person, Float32], age: Tensor1[Person, Int32])
 *
 * It is the way back from `toRows`: `people.toColumns(Axis[Person]).toRows` gives the rows again, with an additional
 * column `Person` that holds the positions. A column named like the axis is taken to be that column: it must hold the
 * positions 0, 1, 2, ... in order, and it is not converted, so `record.toRows.toColumns(Axis[Person])` gives the record
 * back.
 *
 * The value type of each tensor is derived from the type of its column.
 * Non-numeric columns such as Strings, can't become tensors and must be encoded or dropped first.
 */

/** Turns a column of values of the Scala type `X` into a vector of the value type `V`. An implementation detail of
  * `toColumns`, which needs an instance per column type; it is public only because `toColumns` is a macro, expanded at
  * the call site.
  */
trait ColumnType[X, V]:
  def toTensor1[L: Label](axis: Axis[L], values: Seq[X]): Tensor1[L, V]

object ColumnType:
  given ColumnType[Float, Float32] with
    def toTensor1[L: Label](axis: Axis[L], values: Seq[Float]): Tensor1[L, Float32] = values.toTensor1(axis)
  given ColumnType[Double, Float64] with
    def toTensor1[L: Label](axis: Axis[L], values: Seq[Double]): Tensor1[L, Float64] = values.toTensor1(axis)
  given ColumnType[Byte, Int8] with
    def toTensor1[L: Label](axis: Axis[L], values: Seq[Byte]): Tensor1[L, Int8] = values.toTensor1(axis)
  given ColumnType[Short, Int16] with
    def toTensor1[L: Label](axis: Axis[L], values: Seq[Short]): Tensor1[L, Int16] = values.toTensor1(axis)
  given ColumnType[Int, Int32] with
    def toTensor1[L: Label](axis: Axis[L], values: Seq[Int]): Tensor1[L, Int32] = values.toTensor1(axis)
  given ColumnType[Long, Int64] with
    def toTensor1[L: Label](axis: Axis[L], values: Seq[Long]): Tensor1[L, Int64] = values.toTensor1(axis)
  given ColumnType[Boolean, Bool] with
    def toTensor1[L: Label](axis: Axis[L], values: Seq[Boolean]): Tensor1[L, Bool] = values.toTensor1(axis)

  /** The columns of `rows` with the given indices as vectors along `axis`. */
  private def columns[L: Label](rows: Seq[Product], axis: Axis[L], columnTypes: Seq[(Int, ColumnType[?, ?])]): Tuple =
    val vectors = columnTypes.map: (i, columnType) =>
      columnType.asInstanceOf[ColumnType[Any, Any]].toTensor1(axis, rows.map(_.productElement(i)))
    Tuple.fromArray(vectors.toArray[Any])

  /** Requires that the column with the given index, which is named like the axis, holds the positions 0, 1, 2, ... */
  private def checkPositions(rows: Seq[Product], column: Int, axisName: String): Unit =
    for (row, i) <- rows.iterator.zipWithIndex do
      val position = row.productElement(column)
      require(
        position == i,
        s"The column $axisName has the name of the axis, so it must hold the positions 0, 1, 2, ... in order, but row $i holds $position"
      )

  /** `rows.toColumns(axis)`: calls `columns` and gives the result the named tuple type
    * `(<column>: Tensor1[L, V], ...)`, which only a macro can derive from the column types.
    */
  def toColumnsMacro[N <: Tuple: Type, Xs <: Tuple: Type, L: Type](
      rows: Expr[Seq[NamedTuple[N, Xs]]],
      axis: Expr[Axis[L]],
      label: Expr[Label[L]]
  )(using Quotes): Expr[AnyNamedTuple] =
    import quotes.reflect.*
    import NamedTupleTypes.*

    // 1. The names and types of the columns
    val names = fieldNames(TypeRepr.of[N], "The rows must be named tuples, whose names become the names of the columns.")
    val types = tupleElements(TypeRepr.of[Xs])
    def show(tpe: TypeRepr) = tpe.show(using Printer.TypeReprShortCode)

    // 2. A column named like the axis holds its positions, as in rows made by toRows: it is checked and dropped
    val axisName = labelName(TypeRepr.of[L])
    val (positionColumns, valueColumns) = names.zip(types).zipWithIndex.partition { case ((name, _), _) => name == axisName }
    for ((_, tpe), _) <- positionColumns if !(tpe =:= TypeRepr.of[Int]) do
      report.errorAndAbort(
        s"The column $axisName has the name of the axis, so it must hold the positions along it (Int), but it has type " +
          s"${show(tpe)}. Rename the column, or choose another axis."
      )

    // 3. The type of the vector for each other column, and the ColumnType to create it
    val (vectorTypes, columnTypes) = valueColumns.map { case ((name, tpe), i) =>
      tpe.asType match
        case '[x] =>
          Expr.summon[ColumnType[x, ?]] match
            case Some('{ $columnType: ColumnType[`x`, v] }) => (TypeRepr.of[Tensor1[L, v]], '{ (${ Expr(i) }, $columnType) })
            case _                                          =>
              report.errorAndAbort(
                s"The column $name of type ${show(tpe)} can't become a tensor; only columns of type " +
                  "Float, Double, Byte, Short, Int, Long and Boolean can. Encode or drop the column first."
              )
    }.unzip

    // 4. The type of the record
    val vectorNames = valueColumns.map { case ((name, _), _) => name }
    (namesType(vectorNames).asType, tupleType(vectorTypes).asType) match
      case ('[type n <: Tuple; n], '[type v <: Tuple; v]) =>
        '{
          val products = $rows.asInstanceOf[Seq[Product]]
          ${
            val checks = positionColumns.map((_, i) => '{ checkPositions(products, ${ Expr(i) }, ${ Expr(axisName) }) })
            Expr.block(checks, '{ columns(products, $axis, ${ Expr.ofSeq(columnTypes) })(using $label).asInstanceOf[NamedTuple[n, v]] })
          }
        }
      case _ => report.errorAndAbort("Unexpected types of the columns.")

extension [N <: Tuple, Xs <: Tuple](rows: Seq[NamedTuple[N, Xs]])

  /** The columns of the rows as vectors along `axis`, as a record named like the columns: the rows are stacked along
    * `axis`, so its extent is the number of rows. See the description of the conversion for the value types.
    * A column named like the axis, as in rows made by `toRows`, must hold the positions 0, 1, 2, ... in order; it is
    * not converted, so `record.toRows.toColumns(axis)` gives the record back.
    * Not available inside `jit`, as the rows are Scala values.
    */
  transparent inline def toColumns[L](axis: Axis[L])(using label: Label[L]): AnyNamedTuple =
    ${ ColumnType.toColumnsMacro[N, Xs, L]('rows, 'axis, 'label) }
