package dimwit

import dimwit.*
import dimwit.conversions.*
import scala.compiletime.testing.typeCheckErrors

class RowConversionsSuite extends DimwitTest:

  val ab = Tensor2(Axis[A], Axis[B]).fromArray(Array(Array(1.0f, 2.0f, 3.0f), Array(4.0f, 5.0f, 6.0f)))

  describe("toRows"):

    it("names the columns after the axes and the value"):
      val rows: IndexedSeq[(A: Int, B: Int, value: Float)] = ab.toRows
      rows.head.A shouldBe 0
      rows.head.B shouldBe 0
      rows.head.value shouldBe 1.0f

    it("runs in row-major order, the last axis fastest"):
      ab.toRows.map(_.toTuple) shouldBe IndexedSeq(
        (0, 0, 1.0f),
        (0, 1, 2.0f),
        (0, 2, 3.0f),
        (1, 0, 4.0f),
        (1, 1, 5.0f),
        (1, 2, 6.0f)
      )

    it("has the values in the value column"):
      ab.toRows.map(_.value) shouldBe ab.toArray.flatten.toIndexedSeq

    it("converts tensors of any rank"):
      val scalar: IndexedSeq[(value: Int)] = Tensor0(7).toRows
      scalar.map(_.value) shouldBe IndexedSeq(7)

      val vector: IndexedSeq[(A: Int, value: Boolean)] = Tensor1(Axis[A]).fromArray(Array(true, false)).toRows
      vector.map(_.toTuple) shouldBe IndexedSeq((0, true), (1, false))

      val cube = Tensor(Shape3(Axis[A] -> 2, Axis[B] -> 3, Axis[C] -> 4)).fill(0).toRows
      cube.size shouldBe 24
      cube(13).toTuple shouldBe (1, 0, 1, 0)

    it("names primed and merged axes as their labels"):
      val primed: IndexedSeq[(A: Int, `A'`: Int, value: Float)] = Tensor2(Axis[A] -> 2).eye.toRows
      primed.filter(_.value == 1.0f).map(r => (r.A, r.`A'`)) shouldBe IndexedSeq((0, 0), (1, 1))

      val merged: IndexedSeq[(`A*B`: Int, value: Float)] = ab.flatten.toRows
      merged.map(_.`A*B`) shouldBe (0 until 6)

    it("gives no rows for an axis of extent 0"):
      Tensor(Shape2(Axis[A] -> 0, Axis[B] -> 3)).fill(1.0f).toRows shouldBe empty

    it("is not available inside jit"):
      val f = jit((t: Tensor2[A, B, Float32]) =>
        t.toRows
        t
      )
      an[Exception] should be thrownBy f(ab)

  describe("toRows of a record of tensors"):

    val xs = Tensor1(Axis[A]).fromArray(Array(1.0f, 2.0f, 3.0f))
    val ys = Tensor1(Axis[A]).fromArray(Array(10.0f, 20.0f, 30.0f))

    it("gives one value column per tensor, named as in the named tuple"):
      val rows: IndexedSeq[(A: Int, x: Float, y: Float)] = (x = xs, y = ys).toRows
      rows.map(_.toTuple) shouldBe IndexedSeq((0, 1.0f, 10.0f), (1, 2.0f, 20.0f), (2, 3.0f, 30.0f))

    it("allows different value types"):
      val counts = Tensor1(Axis[A]).fromArray(Array(4, 5, 6))
      val flags = Tensor1(Axis[A]).fromArray(Array(true, false, true))
      val rows: IndexedSeq[(A: Int, x: Float, count: Int, flag: Boolean)] = (x = xs, count = counts, flag = flags).toRows
      rows.last.toTuple shouldBe (2, 3.0f, 6, true)

    it("converts tensors of any rank, in row-major order"):
      val doubled = ab *! Tensor0(2.0f)
      val rows: IndexedSeq[(A: Int, B: Int, original: Float, doubled: Float)] = (original = ab, doubled = doubled).toRows
      rows.map(r => (r.A, r.B)) shouldBe ab.toRows.map(r => (r.A, r.B))
      rows.forall(r => r.doubled == 2 * r.original) shouldBe true

    it("converts a single tensor with a named value column"):
      val rows: IndexedSeq[(A: Int, x: Float)] = (x = xs).toRows
      rows.map(_.x) shouldBe IndexedSeq(1.0f, 2.0f, 3.0f)

    it("requires the same extents"):
      val short = Tensor1(Axis[A]).fromArray(Array(1.0f, 2.0f))
      val error = the[IllegalArgumentException] thrownBy (x = xs, y = short).toRows
      error.getMessage should include("same shape")

  describe("compile errors"):

    it("requires tensors with the same axes"):
      val bs = Tensor1(Axis[B]).fromArray(Array(1.0f, 2.0f, 3.0f))
      val errors = typeCheckErrors("(a = ab.select(Axis[B].at(0)), b = bs).toRows")
      errors should not be empty
      errors.head.message should include("same axes")

    it("requires the axes in the same order"):
      val errors = typeCheckErrors("(ab = ab, ba = ab.transpose).toRows")
      errors should not be empty
      errors.head.message should include("same axes in the same order")

    it("requires value column names distinct from the axis names"):
      val errors = typeCheckErrors("(A = ab, y = ab).toRows")
      errors should not be empty
      errors.head.message should include("distinct")

    it("requires names for the tensors"):
      val errors = typeCheckErrors("(ab, ab).toRows")
      errors should not be empty
      errors.head.message should include("named tuple")

    it("requires tensors"):
      val errors = typeCheckErrors("(x = ab, y = 3).toRows")
      errors should not be empty
      errors.head.message should include("must be a tensor")

    it("requires distinct axis names"):
      object other:
        trait A derives Label
      val clash = Tensor(Shape2(Axis[A] -> 1, Axis[other.A] -> 1)).fill(0.0f)
      val errors = typeCheckErrors("clash.toRows")
      errors should not be empty
      errors.head.message should include("distinct")

    it("requires that no axis is named value"):
      trait value derives Label
      val clash = Tensor(Shape1(Axis[value] -> 1)).fill(0.0f)
      val errors = typeCheckErrors("clash.toRows")
      errors should not be empty
      errors.head.message should include("distinct")
