import os
import sys
import argparse
import time
from pathlib import Path

def load_env_file(filepath):
    path = Path(filepath)
    if not path.is_file():
        return
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k = k.strip()
                v = v.strip().strip("'\"")
                if k not in os.environ:
                    os.environ[k] = v
    except Exception as e:
        print(f"[WARN] Error reading {filepath}: {e}")

# Load ~/.env and project .env
load_env_file(Path.home() / ".env")
load_env_file(Path(__file__).resolve().parent.parent / ".env")

DEFAULT_USERNAME = "SohaibAShah"
DEFAULT_CHALLENGE = "financial-stress-prediction-challenge-2026-10-09"

def main():
    parser = argparse.ArgumentParser(description="Zindi Auto-Submit Tool")
    parser.add_argument("--file", type=str, help="Path to submission CSV file")
    parser.add_argument("--comment", type=str, default="", help="Submission comment (default: empty)")
    parser.add_argument("--username", type=str, default=DEFAULT_USERNAME, help="Zindi username")
    parser.add_argument("--challenge", type=str, default=DEFAULT_CHALLENGE, help="Challenge ID")
    parser.add_argument("--check-only", action="store_true", help="Only check status and leaderboard")
    args = parser.parse_args()

    auth_token = os.getenv("ZINDI_AUTH_TOKEN")
    password = os.getenv("ZINDI_PASSWORD")

    if not auth_token and not password:
        print("\n[ERROR] No Zindi credentials found in ~/.env or project .env!")
        print("Please configure ZINDI_PASSWORD using the safe terminal command:")
        print('printf "Enter ZINDI_PASSWORD (typing hidden): " && read -s val && echo && echo "ZINDI_PASSWORD=$val" >> ~/.env && echo "Saved."\n')
        sys.exit(1)

    from zindi.platform_api import ZindiPlatformAPI
    from zindi.user import Zindian

    user = None
    if password:
        try:
            print(f"[AUTH] Signing in to Zindi as {args.username}...")
            user = Zindian(username=args.username, fixed_password=password, to_print=False)
            token = user._Zindian__auth_data["auth_token"]
            # Cache auth token in ~/.env if not already there
            if not auth_token:
                with open(Path.home() / ".env", "a") as f:
                    f.write(f"\nZINDI_AUTH_TOKEN={token}\n")
                print("[AUTH] Successfully authenticated and cached ZINDI_AUTH_TOKEN.")
        except Exception as e:
            print(f"[ERROR] Failed to sign in with password: {e}")
            if not auth_token:
                sys.exit(1)

    if user is None and auth_token:
        print(f"[AUTH] Using existing ZINDI_AUTH_TOKEN...")
        api = ZindiPlatformAPI(
            base_api="https://api.zindi.africa/v1/competitions",
            default_headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/144.0.0.0 Safari/537.36"
            }
        )
        if args.file:
            print(f"[SUBMIT] Submitting file: {args.file} (comment='{args.comment}')")
            res = api.submit_file(
                auth_token=auth_token,
                challenge_id=args.challenge,
                filepath=args.file,
                comment=args.comment
            )
            print(f"[SUBMIT RESULT] {res}")
            return

    if user is not None:
        user.select_a_challenge(challenge_id=args.challenge, to_print=False)
        rem = user.remaining_subimissions
        print(f"[STATUS] Submissions remaining today: {rem}")
        rank = user.my_rank
        print(f"[STATUS] Current Leaderboard Rank: #{rank}")

        if args.file and not args.check_only:
            file_path = str(Path(args.file).resolve())
            print(f"\n[SUBMIT] Submitting {file_path} with comment='{args.comment}'...")
            sub_res = user.submit(filepaths=[file_path], comments=[args.comment], to_print=True)
            print(f"[RESULT] {sub_res}")

            print("\n[INFO] Waiting 15 seconds for evaluation...")
            time.sleep(15)

            board = user.submission_board(to_print=True, per_page=5)
            new_rank = user.my_rank
            print(f"\n[LEADERBOARD] Updated Rank: #{new_rank}")

if __name__ == "__main__":
    main()
