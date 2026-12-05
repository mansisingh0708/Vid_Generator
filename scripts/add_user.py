"""Manage accounts from the command line. People normally sign up on the web
page themselves; this is for you, the person who runs the app.

    uv run python -m scripts.add_user sam@example.com --password "a long password"
                                        # a new account, ready to use
    uv run python -m scripts.add_user sam@example.com --requests-per-minute 300
                                        # change someone's request limit
    uv run python -m scripts.add_user sam@example.com --token
                                        # print a login token (JWT) for scripts and the load test
    uv run python -m scripts.add_user sam@example.com --give-credits 50
                                        # a present (or a refund): adds 50 credits
    uv run python -m scripts.add_user --list
    uv run python -m scripts.add_user --remove sam@example.com

With Docker, run it inside the web server's container, so it uses Postgres:
    docker compose exec api python -m scripts.add_user --list
"""

import argparse

from shared.accounts import (AccountError, create_account, find_account, give_credits, list_accounts,
                             make_token, remove_account, set_requests_per_minute)
from shared.config import REQUESTS_PER_MINUTE, SESSION_DAYS, get_settings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("email", nargs="?")
    parser.add_argument("--password", help="make a new account with this password")
    parser.add_argument("--name", default="", help="the name shown on the page")
    parser.add_argument("--requests-per-minute", type=int)
    parser.add_argument("--token", action="store_true", help=f"print a login token (JWT, valid {SESSION_DAYS} days)")
    parser.add_argument("--give-credits", type=float, metavar="N", help="add N credits to the account")
    parser.add_argument("--list", action="store_true", help="show every account")
    parser.add_argument("--remove", metavar="EMAIL", help="delete this account (their videos stay)")
    args = parser.parse_args()
    jobs_dir = get_settings().jobs_dir

    if args.list:
        for account in list_accounts(jobs_dir):
            ways = " + ".join(w for w, has in (("password", account.has_password), ("Google", account.has_google)) if has)
            print(f"{account.email} ({account.name}): {ways}, {account.credits:g} credits, "
                  f"{account.requests_per_minute} requests a minute")
        return
    if args.remove:
        print("Removed." if remove_account(jobs_dir, args.remove) else f"There is no account {args.remove!r}.")
        return
    if not args.email:
        parser.error("give an email, --list or --remove EMAIL")

    try:
        if args.password:
            create_account(jobs_dir, args.email, args.password, args.name,
                           requests_per_minute=args.requests_per_minute or REQUESTS_PER_MINUTE)
            print(f"Made the account {args.email}. Log in on the page.")
    except AccountError as error:
        raise SystemExit(str(error)) from None

    account = find_account(jobs_dir, args.email)
    if account is None:
        raise SystemExit(f"There is no account {args.email!r}. Add --password to make one.")
    if args.requests_per_minute:
        set_requests_per_minute(jobs_dir, account.email, args.requests_per_minute)
        print(f"{account.email} may now send {args.requests_per_minute} requests a minute.")
    if args.give_credits:
        give_credits(jobs_dir, account.email, args.give_credits)
        print(f"{account.email} now has {find_account(jobs_dir, account.email).credits:g} credits.")
    if args.token:
        print(f"Login token (send it as 'Authorization: Bearer <token>'; valid {SESSION_DAYS} days):\n")
        print(f"    {make_token(account.email)}\n")


if __name__ == "__main__":
    main()
