package dimwit.conversions

import dimwit.prime.Prime
import dimwit.|*|
import dimwit.|+|

import scala.quoted.*

/** Helpers for the macros `toRows` and `toColumns`, to take apart and build the types of named tuples. */
private[conversions] object NamedTupleTypes:

  /** The element types of a tuple type. */
  def tupleElements(using Quotes)(tpe: quotes.reflect.TypeRepr): List[quotes.reflect.TypeRepr] =
    import quotes.reflect.*
    tpe.dealias.simplified match
      case t if t =:= TypeRepr.of[EmptyTuple]                                                              => Nil
      case AppliedType(tc, List(head, tail)) if tc.typeSymbol == TypeRepr.of[Any *: EmptyTuple].typeSymbol => head :: tupleElements(tail)
      case AppliedType(tc, args) if defn.isTupleClass(tc.typeSymbol)                                       => args
      case other                                                                                           => report.errorAndAbort(s"The shape ${other.show} must be a concrete tuple of labels to convert the tensor to rows.")

  /** The tuple type with the given element types, the reverse of `tupleElements`. */
  def tupleType(using Quotes)(elements: List[quotes.reflect.TypeRepr]): quotes.reflect.TypeRepr =
    import quotes.reflect.*
    elements.foldRight(TypeRepr.of[EmptyTuple]): (head, tail) =>
      (head.asType, tail.asType) match
        case ('[h], '[type t <: Tuple; t]) => TypeRepr.of[h *: t]
        case _                             => report.errorAndAbort(s"Unexpected tuple type ${tail.show}.")

  /** The type of the names of a named tuple, e.g. `("x", "y")` as a type. */
  def namesType(using Quotes)(names: List[String]): quotes.reflect.TypeRepr =
    import quotes.reflect.*
    tupleType(names.map(n => ConstantType(StringConstant(n))))

  /** The names in the type `N` of a `NamedTuple[N, V]`, the reverse of `namesType`. A plain tuple is also a NamedTuple
    * (its lower bound), with the names inferred as `Tuple`; it is rejected with the message `notNamed`.
    */
  def fieldNames(using Quotes)(names: quotes.reflect.TypeRepr, notNamed: String): List[String] =
    import quotes.reflect.*
    if names.dealias.simplified =:= TypeRepr.of[Tuple] then report.errorAndAbort(notNamed)
    tupleElements(names).map:
      case ConstantType(StringConstant(name)) => name
      case _                                  => report.errorAndAbort(notNamed)

  /** The same names as `Label`: the simple name of the type, with the rules of Prime, |*| and |+|. */
  def labelName(using Quotes)(tpe: quotes.reflect.TypeRepr): String =
    import quotes.reflect.*
    val primeSymbol = TypeRepr.of[Prime[Any]].typeSymbol
    val combinedSymbol = TypeRepr.of[Any |*| Any].typeSymbol
    val concatenatedSymbol = TypeRepr.of[Any |+| Any].typeSymbol
    tpe.dealias.simplified match
      case AppliedType(tc, List(l)) if tc.typeSymbol == primeSymbol             => s"${labelName(l)}'"
      case AppliedType(tc, List(l1, l2)) if tc.typeSymbol == combinedSymbol     => s"${labelName(l1)}*${labelName(l2)}"
      case AppliedType(tc, List(l1, l2)) if tc.typeSymbol == concatenatedSymbol => s"${labelName(l1)}+${labelName(l2)}"
      case other if !other.typeSymbol.isClassDef                                =>
        report.errorAndAbort(s"The axis ${other.show} must be a concrete label type to convert the tensor to rows.")
      case other => other.typeSymbol.name
