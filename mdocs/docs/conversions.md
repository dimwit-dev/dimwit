# Converting tensors to and from Scala sequences and named tuples

The conversions module provides functionality to convert tensors to and from Scala sequences. The conversions are provided as extension methods on tensors and sequences, so you need to import them explicitly:

```scala mdoc:silent
import dimwit.*
import dimwit.conversions.*
```

Note that with all the methods that we will discuss in the following, we are crossing the boundary to Scala and hence convert between
the tensor types and raw Scala types. This means that these conversions are not meant to be used in tensor computation, but only at the boundaries of our computation, when data needs to be manipulated, pre/postprocessed or plotted using standard Scala code. In particular, they cannot be used inside `jit`.

As an example, we use weather data of two cities over three days:

```scala mdoc:silent
trait City derives Label
trait Day derives Label
```

## Converting to and from (nested) sequences

The most basic conversion is the one between a tensor of rank 1 or 2 and a (nested) sequence of the same shape. When converting from a tensor to a sequence, the axis labels are dropped and the result is a
plain nested sequence of the tensor's values:

```scala mdoc:silent
val bernTemp: Tensor1[Day, Float32] = Tensor1(Axis[Day]).fromArray(Array(8.0f, 9.5f, 7.0f))
val bernTempSeq: Seq[Float] = bernTemp.toSeq

val temp: Tensor2[City, Day, Float32] = Tensor2(Axis[City], Axis[Day]).fromArray(Array(Array(8.0f, 9.5f, 7.0f), Array(11.0f, 12.5f, 10.0f)))
val tempSeq: Seq[Seq[Float]] = temp.toSeq
```

Consequently, the conversion from a sequence to a tensor requires the shape of the tensor to be specified explicitly, and the sequence must have the same shape as the tensor. The value type of the tensor is derived from the element type (e.g. `Float` becomes `Float32`):

```scala mdoc:silent
val baselTempSeq: Seq[Float] = Seq(11.0f, 12.5f, 10.0f)
val baselTemp: Tensor1[Day, Float32] = baselTempSeq.toTensor1(Axis[Day])

val rainSeq: Seq[Seq[Float]] = Seq(Seq(0.0f, 2.5f, 1.0f), Seq(4.0f, 0.0f, 0.5f))
val rain: Tensor2[City, Day, Float32] = rainSeq.toTensor2(Axis[City], Axis[Day])
```

## Converting tensors to rows of named tuples and back

An alternative is to convert a tensor to a sequence of named tuples. A sequence of named tuples can
be thought of as a table or data frame, where each named tuple represents a row. Converting to
a data frame is very useful for plotting, or if more advanced data manipulation is needed.

### Converting single tensors to rows of named tuples
Let's start with the simplest case: a single tensor. The conversion to rows of named tuples is done with the `toRows` method, which returns an `IndexedSeq` of named tuples.
The axes of the tensor become the columns of the table, and the values of the tensor are stored in a column called `value`.

```scala mdoc:silent
val tempRows: IndexedSeq[(City: Int, Day: Int, value: Float)] = temp.toRows
```

The corresponding table is what is called the *long format* in data frame libraries, where each row represents a single value of the tensor, and the axes are represented as columns. The `value` column contains the values of the tensor. It is a format that plotting libraries such as [Vega-Lite](https://vega.github.io/vega-lite/) can use directly.

### Converting records of tensors to rows of named tuples

The conversion to and from data frames is most straightforward when a tensor is of rank 1 (i.e. a `Tensor1`). In this case, the tensor can be thought of as just a single column of values.
Given a named tuple of such rank 1 tensors (which we call a record of tensors), we can thus use the `toRows` method to convert it to a data frame with one row per position of the tensors, and one column per field of the named tuple.
(`toRows` also converts named tuples of tensors of higher rank, as long as all tensors have the same axes. The conversion back with `toColumns`, however, is only possible for rank 1.)

```scala mdoc:silent
val bernRain: Tensor1[Day, Float32] = Tensor1(Axis[Day]).fromArray(Array(0.0f, 2.5f, 1.0f))

val bern: (temp: Tensor1[Day, Float32], rain: Tensor1[Day, Float32]) = (temp = bernTemp, rain = bernRain)
val bernRows: IndexedSeq[(Day: Int, temp: Float, rain: Float)] = bern.toRows
```
In this case, the resulting table will have three rows (one for each position of the tensors), and three columns: `Day`, `temp`, and `rain`. The `Day` column contains the positions of the tensors, and the `temp` and `rain` columns contain the values of the corresponding tensors.

It is also possible to convert back from rows of named tuples to a record of tensors using the
`toColumns` method, which takes the axis along which the rows are stacked. The names of the fields of the named tuples are used to determine the names of the fields of the resulting record of tensors. If there is a column that is named like the axis (here `Day`), it must hold the positions 0, 1, 2, ... in order, and it is dropped. The values of the tensors are taken from the corresponding columns of the named tuples.

```scala mdoc:silent
val bernAgain: (temp: Tensor1[Day, Float32], rain: Tensor1[Day, Float32]) = bernRows.toColumns(Axis[Day])
```
