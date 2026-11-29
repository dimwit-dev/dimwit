package dimwit.tensor

import dimwit.*
import dimwit.conversions.*
import dimwit.random.Random
import dimwit.stats.{Categorical, Prob}

class IdxSuite extends DimwitTest:

  // value at (a, b) is 10a + b
  val grid = Tensor2(Axis[A], Axis[B]).fromArray(Array.tabulate(2, 3)((a, b) => 10.0f * a + b))

  describe("creation"):

    it("Idx(axis)(index) creates a position, stored as int32"):
      val i = Idx(Axis[B])(2)
      i.item shouldBe 2
      i.dtype shouldBe DType.Int32

    it("fromInt32 turns integers into positions along an axis, keeping their values"):
      val positions: Tensor1[C, Idx[B]] = Idx.fromInt32(Axis[B])(Tensor1(Axis[C]).fromArray(Array(2, 0, 1)))
      positions.toSeq shouldBe Seq(2, 0, 1)

    it("asInt32 converts back"):
      Idx(Axis[B])(2).asInt32 shouldEqual Tensor0(2)

    it("there is no Int fill, fromArray or literal for Idx"):
      "Tensor(Shape1(Axis[A] -> 2), VType[Idx[B]]).fill(0)" shouldNot compile
      "Tensor1(Axis[A], VType[Idx[B]]).fromArray(Array(0, 1))" shouldNot compile
      "Tensor0(VType[Idx[B]])(0)" shouldNot compile

  describe("operations"):

    it("positions can be compared"):
      val p = Idx.fromInt32(Axis[B])(Tensor1(Axis[C]).fromArray(Array(2, 0, 1)))
      val one = Idx(Axis[B])(1)
      (p >! one).toSeq shouldBe Seq(true, false, false)
      p.elementEquals_!(one).toSeq shouldBe Seq(false, false, true)

    it("there is no arithmetic on positions"):
      val p = Idx(Axis[B])(1)
      "p + p" shouldNot compile
      "p.sum" shouldNot compile

    it("positions along different axes cannot be mixed"):
      val pb = Idx(Axis[B])(1)
      val pa = Idx(Axis[A])(1)
      "pa < pb" shouldNot compile

    it("where, stack and jit work with positions"):
      val p0 = Idx(Axis[B])(0)
      val p2 = Idx(Axis[B])(2)
      where(Tensor0(true), p2, p0).item shouldBe 2
      stack(Seq(p0, p2), Axis[C]).toSeq shouldBe Seq(0, 2)
      jit((p: Tensor0[Idx[B]]) => p)(p2).item shouldBe 2

  describe("selecting"):

    it("select at a position along the axis"):
      val maxColumn: Tensor0[Idx[B]] = grid(Axis[A].at(0)).argmax(Axis[B]) // row 0 is [0, 1, 2]
      grid.select(Axis[B].at(maxColumn)).toSeq shouldBe Seq(2.0f, 12.0f)

    it("select at positions along the axis replaces the axis"):
      val positions = Idx.fromInt32(Axis[B])(Tensor1(Axis[C]).fromArray(Array(2, 0)))
      val res: Tensor2[A, C, Float32] = grid.select(Axis[B].at(positions))
      res.toSeq shouldBe Seq(Seq(2.0f, 0.0f), Seq(12.0f, 10.0f))

    it("updated at a position along the axis"):
      val firstRow: Tensor0[Idx[A]] = grid.sum(Axis[B]).argmin(Axis[A]) // row 0 has the smallest sum
      val res = grid.updated(Axis[A].at(firstRow))(Tensor(Shape1(Axis[B] -> 3)).fill(-1.0f))
      res.toSeq shouldBe Seq(Seq(-1.0f, -1.0f, -1.0f), Seq(10.0f, 11.0f, 12.0f))

    it("window starting at a position along the axis"):
      val start: Tensor0[Idx[B]] = Tensor1(Axis[B]).fromArray(Array(5.0f, 1.0f, 3.0f)).argmin(Axis[B]) // 1
      grid.select(Axis[B].at(start, 2)).toSeq shouldBe Seq(Seq(1.0f, 2.0f), Seq(11.0f, 12.0f))

    it("positions along another axis are rejected"):
      val pa = Idx(Axis[A])(1)
      "grid.select(Axis[B].at(pa))" shouldNot compile
      val pas = Idx.fromInt32(Axis[A])(Tensor1(Axis[C]).fromArray(Array(1, 0)))
      "grid.select(Axis[B].at(pas))" shouldNot compile

    it("a scalar Int32 index is still accepted, e.g. a loop index"):
      grid.select(Axis[B].at(Tensor0(2))).toSeq shouldBe Seq(2.0f, 12.0f)

    it("a vector of Int32 indices is rejected, it must be converted with fromInt32"):
      val ints = Tensor1(Axis[C]).fromArray(Array(2, 0))
      "grid.select(Axis[B].at(ints))" shouldNot compile
      grid.select(Axis[B].at(Idx.fromInt32(Axis[B])(ints))).toSeq shouldBe Seq(Seq(2.0f, 0.0f), Seq(12.0f, 10.0f))

  describe("producers"):

    it("argmax and argmin give positions along the reduced axis"):
      val maxB: Tensor1[A, Idx[B]] = grid.argmax(Axis[B])
      val minA: Tensor1[B, Idx[A]] = grid.argmin(Axis[A])
      maxB.toSeq shouldBe Seq(2, 2)
      minA.toSeq shouldBe Seq(0, 0, 0)

    it("argmax can select along the reduced axis, e.g. the maximum of each row"):
      val maxB = grid.argmax(Axis[B])
      val rowMax = zipvmap(Axis[A])(grid, maxB)((row, i) => row.select(Axis[B].at(i)))
      rowMax shouldEqual grid.max(Axis[B])

    it("argsort gives a permutation of the sorted axis"):
      val v = Tensor1(Axis[B]).fromArray(Array(3.0f, 1.0f, 2.0f))
      val order: Tensor1[B, Idx[B]] = v.argsort(Axis[B])
      v.select(Axis[B].at(order)) shouldEqual v.sort(Axis[B])

    it("permutation gives positions along its axis"):
      val perm: Tensor1[A, Idx[A]] = Random.permutation(Axis[A] -> 2)(Random.Key(0))
      perm.toSeq.sorted shouldBe Seq(0, 1)
      grid.select(Axis[A].at(perm)).shape shouldBe grid.shape

    it("Categorical samples positions along its axis"):
      val dist = Categorical(Prob(Tensor1(Axis[B]).fromArray(Array(0.0f, 0.0f, 1.0f))))
      val sample: Tensor0[Idx[B]] = dist.sample(Random.Key(0))
      sample.item shouldBe 2
      grid.select(Axis[B].at(sample)).toSeq shouldBe Seq(2.0f, 12.0f)
      "grid.select(Axis[A].at(sample))" shouldNot compile
