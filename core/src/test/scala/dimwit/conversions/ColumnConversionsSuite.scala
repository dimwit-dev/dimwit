package dimwit

import dimwit.*
import dimwit.conversions.*
import scala.compiletime.testing.typeCheckErrors

class ColumnConversionsSuite extends DimwitTest:

  val people: IndexedSeq[(height: Float, weight: Float, age: Int)] =
    IndexedSeq((height = 1.80f, weight = 75.0f, age = 30), (height = 1.65f, weight = 60.0f, age = 25))

  describe("toColumns"):

    it("stacks each column into a vector along the axis, named as the column"):
      val record: (height: Tensor1[A, Float32], weight: Tensor1[A, Float32], age: Tensor1[A, Int32]) =
        people.toColumns(Axis[A])
      record.height.toSeq shouldBe IndexedSeq(1.80f, 1.65f)
      record.weight.toSeq shouldBe IndexedSeq(75.0f, 60.0f)
      record.age.toSeq shouldBe IndexedSeq(30, 25)

    it("derives the value types from the column types"):
      val rows = IndexedSeq((d = 1.5, b = 1.toByte, s = 2.toShort, l = 3L, flag = true))
      val record: (d: Tensor1[A, Float64], b: Tensor1[A, Int8], s: Tensor1[A, Int16], l: Tensor1[A, Int64], flag: Tensor1[A, Bool]) =
        rows.toColumns(Axis[A])
      record.flag.toSeq shouldBe IndexedSeq(true)

    it("is the way back from toRows"):
      val record = people.toColumns(Axis[A])
      val rows: IndexedSeq[(A: Int, height: Float, weight: Float, age: Int)] = record.toRows
      rows.map(r => (height = r.height, weight = r.weight, age = r.age)) shouldBe people
      rows.map(_.A) shouldBe IndexedSeq(0, 1)

    it("takes a column named like the axis as its positions, so the round trip gives the record back"):
      val record = people.toColumns(Axis[A])
      val back: (height: Tensor1[A, Float32], weight: Tensor1[A, Float32], age: Tensor1[A, Int32]) =
        record.toRows.toColumns(Axis[A])
      back.height.toSeq shouldBe record.height.toSeq
      back.age.toSeq shouldBe record.age.toSeq

    it("requires the positions 0, 1, 2, ... in a column named like the axis"):
      val shuffled = IndexedSeq((A = 1, x = 1.0f), (A = 0, x = 2.0f))
      val error = the[IllegalArgumentException] thrownBy shuffled.toColumns(Axis[A])
      error.getMessage should include("row 0 holds 1")

    it("gives vectors of extent 0 for no rows"):
      val record = IndexedSeq.empty[(x: Float, y: Int)].toColumns(Axis[A])
      record.x.shape.dimensions shouldBe List(0)

  describe("compile errors"):

    it("requires columns of a numeric or Boolean type"):
      val rows = IndexedSeq((name = "Bern", altitude = 540))
      val errors = typeCheckErrors("rows.toColumns(Axis[A])")
      errors should not be empty
      errors.head.message should include("The column name of type String can't become a tensor")

    it("requires a column named like the axis to hold Int positions"):
      val rows = IndexedSeq((A = "first", x = 1.0f))
      val errors = typeCheckErrors("rows.toColumns(Axis[A])")
      errors should not be empty
      errors.head.message should include("must hold the positions along it")

    it("requires named columns"):
      val rows = IndexedSeq((1.0f, 2))
      val errors = typeCheckErrors("rows.toColumns(Axis[A])")
      errors should not be empty
