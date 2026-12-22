"""Verify access to the current user's Kaggle account without writing cloud resources."""
import argparse
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify existing login only")
    args = parser.parse_args()

    from kaggle import api
    from requests import RequestException

    if not api.get_config_value("username"):
        if args.check:
            raise SystemExit("No active login. Run setup-kaggle.cmd or python setup_kaggle.py.")
        print("Sign in to Kaggle and authorize the CLI in your browser.", flush=True)
        result = subprocess.run([sys.executable, "-m", "kaggle", "auth", "login"])
        if result.returncode:
            raise SystemExit(result.returncode)
        api.authenticate()

    username = api.get_config_value("username")
    if not username:
        raise SystemExit("Kaggle did not return a username.")
    try:
        api.kernels_list(mine=True, page_size=1)
    except RequestException as exc:
        status = exc.response.status_code if exc.response is not None else type(exc).__name__
        raise SystemExit(f"Kaggle account check failed ({status}). Check your network and credentials.") from None
    print(f"Connected to Kaggle as {username}")


if __name__ == "__main__":
    main()
