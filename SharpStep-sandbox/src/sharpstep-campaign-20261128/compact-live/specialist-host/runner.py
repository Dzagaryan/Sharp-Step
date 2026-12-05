"""Same published source, controller, and receiver with only the optional decoder replaced."""
from pathlib import Path
import importlib.util
import sys

here = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("prior_controller", here.parent / "paced-refine/runner.py")
prior = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)
prior.HERE = here
prior.native.HERE = here

if __name__ == "__main__":
    prior.run(sys.argv[1], sys.argv[2], "Revise")
