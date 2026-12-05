"""Credits: how many a person has, and buying more with Razorpay.

    GET  /api/credits          your credits, the packs on sale, and whether payments are set up
    POST /api/credits/order    {"pack": "starter"}: Razorpay makes an order; the page opens Razorpay's window
    POST /api/credits/verify   what that window hands back: checked, then the credits are added (once)

How one purchase works (Razorpay's "Standard Checkout"):
1. The page asks us for an order. We ask Razorpay to make one (the amount is in
   paise: ₹99 = 9900), and note it in the payments table as "created".
2. The page opens Razorpay's own payment window (UPI, card, net banking...). Card
   and UPI details are typed there, never into our page, so we never see them.
3. When the person has paid, Razorpay gives the page three things: the order ID,
   the payment ID and a "signature".
4. The page sends them here. The signature is an HMAC fingerprint of
   "order_id|payment_id" made with our secret key, which only we and Razorpay
   know. If ours matches, nobody faked the payment: the order becomes "paid" and
   the credits are added. A second try with the same order adds nothing.

Test mode: keys that start with rzp_test_ take no real money (Razorpay's test
cards, or the UPI ID success@razorpay). Without RAZORPAY_KEY_ID and
RAZORPAY_KEY_SECRET the page says that payments are not set up yet.
"""

import hashlib
import hmac
import secrets

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field
from sqlalchemy import update

from api.routes import check_login
from shared import metrics
from shared.accounts import find_account
from shared.config import CREDIT_PACKS, get_settings
from shared.database import AccountRow, PaymentRow, open_session
from shared.schemas import utc_now

RAZORPAY_ORDERS = "https://api.razorpay.com/v1/orders"

router = APIRouter(prefix="/api/credits", dependencies=[Depends(check_login)])


class Order(BaseModel):
    pack: str = Field(max_length=40)


class Paid(BaseModel):
    order_id: str = Field(max_length=100)
    payment_id: str = Field(max_length=100)
    signature: str = Field(max_length=200)


@router.get("")
def my_credits(request: Request) -> dict:
    user = request.state.user
    packs = [{"id": name, "credits": credits, "price_inr": price} for name, (credits, price) in CREDIT_PACKS.items()]
    return {"credits": user.credits if user else None, "packs": packs, "payments_ready": payments_ready(),
            "key_id": get_settings().razorpay_key_id}


@router.post("/order")
def make_order(body: Order, request: Request) -> dict:
    user = _logged_in(request)
    if body.pack not in CREDIT_PACKS:
        raise HTTPException(400, f"There is no pack {body.pack!r}.")
    if not payments_ready():
        raise HTTPException(503, "Payments are not set up yet (RAZORPAY_KEY_ID and RAZORPAY_KEY_SECRET).")
    credits, price = CREDIT_PACKS[body.pack]
    try:
        order = razorpay_order(price * 100, receipt=f"cm_{secrets.token_hex(8)}",
                               notes={"email": user.email, "pack": body.pack})
    except httpx.HTTPError as error:
        raise HTTPException(502, f"Razorpay did not answer ({error}). Please try again.") from error
    with open_session(request.app.state.runner.jobs_dir) as db:
        db.add(PaymentRow(order_id=order["id"], email=user.email, pack=body.pack, credits=credits,
                          amount=price * 100, status="created", created_at=utc_now().isoformat()))
        db.commit()
    return {"order_id": order["id"], "amount": price * 100, "currency": "INR", "credits": credits,
            "key_id": get_settings().razorpay_key_id, "name": user.name, "email": user.email}


@router.post("/verify")
def verify_payment(body: Paid, request: Request) -> dict:
    user = _logged_in(request)
    if not signature_is_right(body.order_id, body.payment_id, body.signature):
        raise HTTPException(400, "This payment could not be checked. If money was taken, contact us with "
                                 f"payment ID {body.payment_id}.")
    jobs_dir = request.app.state.runner.jobs_dir
    with open_session(jobs_dir) as db:
        payment = db.get(PaymentRow, body.order_id)
        if payment is None or payment.email != user.email:
            raise HTTPException(404, "There is no such order for your account.")
        credits = payment.credits
        # "Mark it paid, if it is still only created" in one UPDATE: if the page sends
        # the same payment twice at once, only one of them changes the row.
        mark_paid = (update(PaymentRow)
                     .where(PaymentRow.order_id == body.order_id, PaymentRow.status == "created")
                     .values(status="paid", payment_id=body.payment_id, paid_at=utc_now().isoformat()))
        first_time = db.execute(mark_paid).rowcount == 1
        if first_time:
            db.execute(update(AccountRow)
                       .where(AccountRow.email == user.email)
                       .values(credits=AccountRow.credits + credits))
        db.commit()  # both changes are saved together, or neither is
    if first_time:
        metrics.CREDITS_SOLD.labels(payment.pack).inc(credits)
    return {"added": credits if first_time else 0, "credits": find_account(jobs_dir, user.email).credits}


# ── Razorpay ───────────────────────────────────────────────────────────────


def payments_ready() -> bool:
    settings = get_settings()
    return bool(settings.razorpay_key_id and settings.razorpay_key_secret)


def razorpay_order(amount_paise: int, receipt: str, notes: dict) -> dict:
    """Ask Razorpay to make an order. Logs in with our key ID and secret (HTTP basic auth)."""
    settings = get_settings()
    response = httpx.post(RAZORPAY_ORDERS, timeout=20, auth=(settings.razorpay_key_id, settings.razorpay_key_secret),
                          json={"amount": amount_paise, "currency": "INR", "receipt": receipt, "notes": notes})
    response.raise_for_status()
    return response.json()


def signature_is_right(order_id: str, payment_id: str, signature: str) -> bool:
    """Razorpay's rule: the signature is HMAC-SHA256 of "order_id|payment_id" with our secret key."""
    expected = hmac.new(get_settings().razorpay_key_secret.encode(), f"{order_id}|{payment_id}".encode(),
                        hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, signature)


def _logged_in(request: Request):
    if request.state.user is None:
        raise HTTPException(400, "Credits need accounts: start the server with login on.")
    return request.state.user
