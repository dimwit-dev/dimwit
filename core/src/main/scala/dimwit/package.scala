import dimwit.jax.Jax
import dimwit.tensor.Axis
import dimwit.tensor.AxisAtIndex
import dimwit.tensor.AxisAtIndices
import dimwit.tensor.AxisAtRange
import dimwit.tensor.AxisAtTensorIndex
import dimwit.tensor.AxisAtTensorIndices
import dimwit.tensor.AxisAtWindow
import dimwit.tensor.AxisExtent
import dimwit.tensor.AxisSelector

import scala.annotation.targetName
package object dimwit:

  import scala.compiletime.ops.string.+

  object StringLabelMath:
    infix type *[A <: String, B <: String] = A + "*" + B

  def gc(): Unit =
    System.gc()
    Jax.gc()

  /** Combination of dimensions / labels
    *
    * Mentally think of this as the "product" of two dimensions.
    */
  @targetName("Combined")
  infix trait |*|[A, B]
  object `|*|`:
    given [A, B](using labelA: Label[A], labelB: Label[B]): Label[A |*| B] with
      val name: String = s"${labelA.name}*${labelB.name}"

  /** Concatenation of dimensions / labels
    *
    * Mentally think of this as the "sum" of two dimensions.
    */
  @targetName("Concatenated")
  infix trait |+|[A, B]
  object `|+|`:
    given [A, B](using labelA: Label[A], labelB: Label[B]): Label[A |+| B] with
      val name: String = s"${labelA.name}+${labelB.name}"

  // Export tensor and related types
  export dimwit.tensor.{Tensor, Tensor0, Tensor1, Tensor2, Tensor3, Tensor4, ElementIndex, Idx}
  export dimwit.tensor.{Shape, Shape0, Shape1, Shape2, Shape3}
  export dimwit.tensor.DType
  export dimwit.tensor.DType.{BFloat16, Float16, Float32, Float64, Int8, Int16, Int32, Int64, UInt8, UInt16, UInt32, Bool}

  export dimwit.tensor.{
    VType,
    Label,
    Labels,
    Axis,
    AxisExtent,
    AxisSelector,
    AxisAtIndex,
    AxisAtRange,
    AxisAtIndices,
    AxisAtTensorIndex,
    AxisAtTensorIndices,
    AxisAtWindow
  }
  export dimwit.tensor.ShapeTypeHelpers.{AxisInTensor, AxisIndex, AxisRemover, AxisReplacer, AxisIndices, AxesRemover, SharedAxisRemover}

  // Export the Prime axis marker and the type classes that manipulate it
  export dimwit.prime.{Prime, PrimeRemover, PrimeRest, PrimeConcat}

  // Export the type classes on value types, e.g. IsFloating
  export dimwit.tensor.ValueTypeClasses.*

  // Export the extension methods on tensors, e.g. `t.relu` or `t.sum(Axis[A])`.
  // The functions they call are exported on the Tensor companion objects, e.g. `Tensor.relu(t)`.
  export dimwit.tensor.tensorops.ElementWiseExtensions.*
  export dimwit.tensor.tensorops.ReductionExtensions.*
  export dimwit.tensor.tensorops.AlongAxisExtensions.*
  export dimwit.tensor.tensorops.ContractionExtensions.*
  export dimwit.tensor.tensorops.ConvolutionExtensions.*
  export dimwit.tensor.tensorops.LinearAlgebraExtensions.*
  export dimwit.tensor.tensorops.StructuralExtensions.*
  export dimwit.tensor.tensorops.FunctionalExtensions.*
  export dimwit.tensor.tensorops.Tensor0Extensions.*
  export dimwit.tensor.tensorops.Tensor1Extensions.*
  export dimwit.tensor.tensorops.Tensor2Extensions.*
  export dimwit.tensor.tensorops.Tensor3Extensions.*
  export dimwit.tensor.ValueExtensions.*

  // Export the functions that have no extension method or operator doing the same, e.g. `maximum(t1, t2)` or `stack(tensors, Axis[A])`.
  export dimwit.tensor.tensorops.ElementWiseOps.{maximum, minimum, maximum_!, minimum_!}
  export dimwit.tensor.tensorops.StructuralOps.{where, where_!, triu, tril, stack, concatenate}
  export dimwit.tensor.tensorops.FunctionalOps.zipvmap
  export dimwit.tensor.tensorops.ControlFlowOps.{scan, foriLoop, whileLoop, cond}
  export dimwit.tensor.tensorops.TensorFocus

  // Export convolution options
  export dimwit.tensor.{Padding, Stride1, Stride2, Stride3}

  export dimwit.linalg.LinearAlgebra.{VectorNormType, MatrixNormType, QRMode}

  // Export devices
  export dimwit.hardware.Device
  // Export automatic differentiation
  export dimwit.autodiff.{Autodiff, Grad}
  // Export tensor trees
  export dimwit.tensortree.{TensorTree, TensorTreeIO, TensorTreeFormat, TreeOf}
  // Export Just-in-Time compilation
  export dimwit.jax.Jit.{jit, jitDonating, jitDonatingUnsafe}
  export dimwit.jax.EagerCleanup.eagerCleanup

  // Export random object
  export dimwit.random.Random
  export dimwit.random.Random.Key

  // export some stats types
  export dimwit.stats.{Prob, LogProb}
  export dimwit.stats.{Distribution, IndependentDistribution, MultivariateDistribution, UnivariateDistribution}

  /** Memory management helpfer making sure
    * all python objects allocated ar freed
    * after the function is executed.
    */
  def withLocalCleanup(f: => Unit): Unit =
    MemoryHelper.withLocalCleanupImpl(f)

  def withLocalCleanup[A: TensorTree](f: => A): A =
    MemoryHelper.withLocalCleanupImpl(f)

  /** Explicitly configures the Python environment before any ScalaPy call.
    * Call this function at the start of your program (before any `py.*` call)
    * to ensure the Python environment is correctly set up.
    *
    * @param performUVSync Whether to run `uv sync` to automatically set up the Python environment based on the project's `pyproject.toml`. Set this to false if you want to manage the Python environment yourself (e.g. with a custom venv or conda env).
    *
    * Env-var overrides:
    *   - DIMWIT_PYTHON_PATH     — path to a specific Python interpreter
    *   - DIMWIT_PYTHON_LIBRARY  — path to a specific libpython shared library
    */
  def initialize(performUVSync: Boolean = true): Unit =
    dimwit.python.PythonSetup.configureScalaPy(performUVSync)
