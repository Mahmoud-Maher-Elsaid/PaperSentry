"""Run the three regression suites with all legacy test writes redirected into V3."""

import argparse
import os
import runpy
import sys
from pathlib import Path
from types import ModuleType

V3 = Path(__file__).resolve().parents[1]
ROOT = V3.parent


def _redirect_v2(scratch: Path, patch, module) -> None:
    from papersentry_v2 import context

    original = context.contained

    def redirected(root, *parts):
        if root == context.V2 and parts[:1] == (".cache",):
            return original(scratch, "v2-cache", *parts[1:])
        if root == module.RUN and parts[:1] == ("explanations",):
            return original(scratch, "v2-explanations", *parts[1:])
        return original(root, *parts)

    patch.setattr(context, "contained", redirected)
    patch.setattr(module, "contained", redirected)
    patch.setattr(module, "run_dir", lambda run_id: original(scratch, run_id))
    # The V2 launcher imports "run" to initialise its environment. The equivalent V3 boot
    # has already configured offline model access and process-local cache paths.
    patch.setitem(sys.modules, "run", ModuleType("run"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=("v3", "v2", "original"))
    arg = parser.parse_args()
    if arg.suite != "v2":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[variable] = "4"
    runpy.run_path(str(V3 / "run.py"), run_name="papersentry_v3_test_runtime")
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    sys.dont_write_bytecode = True
    if arg.suite == "v2":
        sys.path.insert(0, str(ROOT / "v2"))

    import pytest
    from papersentry_v3.paths import contained

    scratch = contained(".cache", "d037-regressions", arg.suite)
    scratch.mkdir(parents=True, exist_ok=True)
    cwd = ROOT if arg.suite == "original" else ROOT / arg.suite
    os.chdir(cwd)

    class RedirectLegacyOutput:
        @pytest.hookimpl(hookwrapper=True)
        def pytest_runtest_call(self, item):
            with pytest.MonkeyPatch.context() as patch:
                if arg.suite == "v2" and item.module.__name__ == "test_explainability":
                    _redirect_v2(scratch, patch, item.module)
                if arg.suite == "original" and item.name.startswith("test_notebook_has_all_sections"):
                    from papersentry.evaluation import figures

                    original = figures.local

                    def redirect_figures(*parts):
                        if parts[:2] == ("artifacts", "figures"):
                            return contained(scratch, "standard-figures", *parts[2:])
                        return original(*parts)

                    patch.setattr(figures, "local", redirect_figures)
                yield

    config = "pyproject.toml" if arg.suite == "original" else "pytest.ini"
    return pytest.main(["-c", config, "-q", "--tb=no", "--basetemp", str(scratch / "pytest"), "tests"],
                       plugins=[RedirectLegacyOutput()])


if __name__ == "__main__":
    raise SystemExit(main())
