"""setup.cmake_build with a CUDA compiler other than the one a build folder was configured with (the DGX Spark,
2026-12-10: CMake deleted the cache and configured again with that variable alone, losing Ninja's path; the configure
stopped with "unable to find a build program corresponding to Ninja").  No GPU, no CMake run.
    python tools/test_setup_cuda_compiler.py"""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import setup  # noqa: E402


class CudaCompilerChange(unittest.TestCase):
    def folder(self, d, compiler):
        b = Path(d) / "build"
        (b / "CMakeFiles" / "3.28.3").mkdir(parents=True)
        (b / "CMakeFiles" / "3.28.3" / "CMakeCUDACompiler.cmake").write_text("x")
        (b / "CMakeCache.txt").write_text(f"CMAKE_CUDA_COMPILER:STRING={compiler}\nCMAKE_MAKE_PROGRAM:FILEPATH=/x/ninja\n")
        return b

    def toolkit(self, d):
        real = Path(d) / "cuda-13.0" / "bin"
        real.mkdir(parents=True)
        (real / "nvcc").write_text("")
        os.symlink(Path(d) / "cuda-13.0", Path(d) / "cuda")
        return real / "nvcc", Path(d) / "cuda" / "bin" / "nvcc"

    def test_the_same_compiler_through_a_link_keeps_the_cached_path(self):
        with tempfile.TemporaryDirectory() as d:
            real, link = self.toolkit(d)
            b = self.folder(d, real)
            defs = ["-DLLAMA_DIR=/l", f"-DCMAKE_CUDA_COMPILER={link}"]
            out = setup.cuda_compiler_change(b, defs)
            self.assertEqual(out, ["-DLLAMA_DIR=/l", f"-DCMAKE_CUDA_COMPILER={real}"])
            self.assertTrue((b / "CMakeCache.txt").exists())           # no reset: Ninja's path stays

    def test_another_compiler_configures_afresh(self):
        with tempfile.TemporaryDirectory() as d:
            real, _ = self.toolkit(d)
            other = Path(d) / "cuda-12.8" / "bin" / "nvcc"
            other.parent.mkdir(parents=True)
            other.write_text("")
            b = self.folder(d, real)
            with mock.patch.object(setup, "say"):
                out = setup.cuda_compiler_change(b, [f"-DCMAKE_CUDA_COMPILER={other}"])
            self.assertEqual(out, [f"-DCMAKE_CUDA_COMPILER={other}"])
            self.assertFalse((b / "CMakeCache.txt").exists())          # CMake's own reset never happens
            self.assertFalse(list((b / "CMakeFiles").glob("*/CMakeCUDACompiler.cmake")))

    def test_unchanged_new_or_without_cuda(self):
        with tempfile.TemporaryDirectory() as d:
            real, _ = self.toolkit(d)
            b = self.folder(d, real)
            for defs in ([f"-DCMAKE_CUDA_COMPILER={real}"], ["-DLLAMA_DIR=/l"]):
                self.assertEqual(setup.cuda_compiler_change(b, defs), defs)
            self.assertTrue((b / "CMakeCache.txt").exists())
            fresh = Path(d) / "new"
            self.assertEqual(setup.cuda_compiler_change(fresh, [f"-DCMAKE_CUDA_COMPILER={real}"]),
                             [f"-DCMAKE_CUDA_COMPILER={real}"])

    def test_cmake_build_uses_it(self):
        with tempfile.TemporaryDirectory() as d:
            real, link = self.toolkit(d)
            b = self.folder(d, real)
            (Path(d) / "CMakeLists.txt").write_text("project(t)\n")   # (a source tree: cmake_build checks for one)
            ran = []
            with mock.patch.object(setup, "run", side_effect=lambda c, **k: ran.append(c) or mock.Mock(returncode=0)), \
                    mock.patch.object(setup, "find_tool", side_effect=lambda n: f"/t/{n}"), \
                    mock.patch.object(setup, "WIN", False):
                setup.cmake_build(Path(d), b, "t", [f"-DCMAKE_CUDA_COMPILER={link}"], None, "x.bat")
            self.assertIn(f"-DCMAKE_CUDA_COMPILER={real}", ran[0])
            self.assertIn("-DCMAKE_MAKE_PROGRAM=/t/ninja", ran[0])


if __name__ == "__main__":
    unittest.main()
