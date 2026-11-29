package dimwit.random

import dimwit.*
import dimwit.conversions.*
import dimwit.jax.Jax
import me.shadaj.scalapy.py

import dimwit.stats.Normal

class RandomSuite extends DimwitTest:
  trait A derives Label
  trait Samples derives Label

  describe("splitToTuple creates tuple"):
    val key = Random.Key(42)
    it("of 'constant int'"):
      val (a, b, c, d, e) = key.splitToTuple(5)
    it("of 'inline val int'"):
      inline val n = 5
      val (a, b, c, d, e) = key.splitToTuple(n)
    it("does not accept 'val int'"):
      val n = 5
      "val (a, b, c, d, e) = key.splitToTuple(n)" shouldNot compile

  it("splitToTensor creates tensor of correct shape"):
    val key = Random.Key(42)
    val n = 5
    val tensorKeys = key.splitToTensor(Axis[Samples] -> n)
    tensorKeys.shape should equal(Shape(Axis[Samples] -> n))

  it("splitToTensor creates same keys as manual split"):

    val key = Random.Key(42)
    val n = 5
    val tensorKeys = key.splitToTensor(Axis[Samples] -> n)

    val splitKeys = key.split(n)
    for i <- 0 until n do
      val tensorKey = tensorKeys.select(Axis[Samples].at(i)).item
      val splitKey = splitKeys(i)
      tensorKey should equal(splitKey)

  it("item returns the jax key"):
    val key = Random.Key(123)
    val tensor0Key = Tensor0[Random.Key](key.jaxKey)
    val extractedKey = tensor0Key.item

    // The extracted key should have the same underlying JAX key
    extractedKey should equal(key)

  it("splitvmap generates same random numbers as individual calls"):
    val key = Random.Key(456)
    val n = 3

    val vmapResults = key.splitvmap(Axis[Samples] -> n)(Normal.standardSample)

    // Generate random numbers using individual calls
    val splitKeys = key.split(n)
    val individualResults = Tensor1(Axis[Samples]).fromArray(
      splitKeys.map(k => Normal.standardSample(k).item).toArray
    )

    vmapResults should approxEqual(individualResults)

  it("permutation creates valid permutation of positions"):
    val key = Random.Key(789)
    val n = 10
    val perm: Tensor1[A, Idx[A]] = Random.permutation(Axis[A] -> n)(key)

    // Check that the permutation has the correct length
    perm.shape should equal(Shape(Axis[A] -> n))

    // Check that it contains every position along A exactly once
    perm.toSeq.sorted shouldBe (0 until n)

    // Applying the permutation to the identity gives the permutation itself
    val identity: Tensor1[A, Idx[A]] = Idx.fromInt32(Axis[A])(Tensor1(Axis[A]).fromRange(0 until n))
    (identity(Axis[A].at(perm)) === perm).item shouldBe true

    // Check that it's actually permuted (for this key it is not the identity)
    (perm === identity).item shouldBe false

  it("permutation with take can shuffle tensor rows"):
    val key = Random.Key(101112)
    trait Row derives Label
    trait Col derives Label

    // Create a 2D tensor with distinct values to verify shuffling
    val original = Tensor2(Axis[Row], Axis[Col]).fromArray(Array(
      Array(0, 1, 2),
      Array(3, 4, 5),
      Array(6, 7, 8),
      Array(9, 10, 11)
    ))

    val rowPerm = Random.permutation(Axis[Row] -> 4)(key)
    val shuffled = original.select(Axis[Row].at(rowPerm))

    shuffled.shape should equal(original.shape)
    shuffled.sum.item shouldBe original.sum.item // sum should be unchanged

    // Check that each row in shuffled exists in original by comparing row sums
    // Original row sums are: [3, 12, 21, 30]
    val shuffledRowSums = (0 until 4).map { i =>
      shuffled.select(Axis[Row].at(i)).sum.item
    }
    val expectedRowSums = Set(3, 12, 21, 30)
    shuffledRowSums.toSet shouldBe expectedRowSums
