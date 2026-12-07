"""Builds the ScamSense message corpus (corpus/messages.csv).

The corpus is synthetic. Every message family below was written by hand to
mirror a real-world pattern (bank KYC scams, delivery-fee scams, promotional
bulk SMS, genuine transaction alerts, and so on). Each family has two or three
phrasings with slots ({brand}, {amount}, {link}, ...) that are filled with
seeded random values, so the same command always produces the same file.

The ``family`` column is used for a *grouped* train/test split: all variants
of one family are either in training or in testing, never both, so the test
score measures how well the model handles message patterns it has not seen.

Run:  python -m training.build_corpus
"""
from __future__ import annotations

import csv
import random
import re
import string
from pathlib import Path

SEED = 2025
VARIANTS_PER_FAMILY = 6
OUT_PATH = Path(__file__).resolve().parents[1] / "corpus" / "messages.csv"

# ---------------------------------------------------------------------------
# Slot pools
# ---------------------------------------------------------------------------
NAMES = ["Rahul", "Priya", "Arjun", "Sneha", "Fathima", "Nikhil", "Ananya", "Irfan",
         "Kavya", "Rohan", "Divya", "Akash", "Meera", "Vishnu", "Aisha", "Joel", "Nandana"]
BANKS = ["SBI", "HDFC Bank", "ICICI Bank", "Axis Bank", "Canara Bank", "Kotak Bank"]
BANK_CODES = {"SBI": "SBIINB", "HDFC Bank": "HDFCBK", "ICICI Bank": "ICICIB",
              "Axis Bank": "AXISBK", "Canara Bank": "CANBNK", "Kotak Bank": "KOTAKB"}
BANK_DOMAINS = {"SBI": "sbi.co.in", "HDFC Bank": "hdfcbank.com", "ICICI Bank": "icicibank.com",
                "Axis Bank": "axisbank.com", "Canara Bank": "canarabank.com", "Kotak Bank": "kotak.com"}
SHOPS = ["Amazon", "Flipkart", "Myntra", "Meesho", "Nykaa"]
SHOP_DOMAINS = {"Amazon": "amazon.in", "Flipkart": "flipkart.com", "Myntra": "myntra.com",
                "Meesho": "meesho.com", "Nykaa": "nykaa.com"}
COURIERS = ["India Post", "Blue Dart", "Delhivery", "DTDC", "Ekart"]
WALLETS = ["Paytm", "PhonePe", "Google Pay", "Amazon Pay"]
SERVICES = ["Netflix", "Microsoft 365", "Apple ID", "Instagram", "LinkedIn", "Google", "Spotify"]
TELCOS = ["Jio", "Airtel", "Vi", "BSNL"]
CITIES = ["Bengaluru", "Mangaluru", "Kochi", "Mysuru", "Hubballi", "Chennai", "Pune"]
COURSES = ["Data Structures", "Machine Learning", "Computer Networks", "DBMS", "Operating Systems"]
SHORTENERS = ["bit.ly", "tinyurl.com", "cutt.ly", "rb.gy", "is.gd", "t.ly", "shorturl.at"]
BAD_TLDS = ["xyz", "top", "online", "info", "click", "live", "shop", "site", "co", "support"]
SPAM_SITES = ["mega-deals-hub.store", "bestloanoffers.in", "shoppers-paradise.net",
              "fitlife-supplements.com", "trendywatch-outlet.com", "quickcash-loans.in",
              "luxeperfume-sale.com", "vastu-remedies.in", "growfollowers.app", "tradingtips-pro.com"]
PRODUCTS = ["smart watches", "wireless earbuds", "branded shoes", "designer sarees", "protein supplements",
            "air fryers", "gaming chairs", "sunglasses", "perfumes", "LED TVs"]


def _digits(rng: random.Random, n: int) -> str:
    return "".join(rng.choice(string.digits) for _ in range(n))


def _token(rng: random.Random, n: int = 6) -> str:
    return "".join(rng.choice(string.ascii_letters + string.digits) for _ in range(n))


def _amount(rng: random.Random, lo: int = 99, hi: int = 49999) -> str:
    value = rng.randint(lo, hi)
    style = rng.choice(["Rs.{:,}", "Rs {:,}", "INR {:,}", "₹{:,}", "Rs.{:,}.00"])
    return style.format(value)


def _slug(text: str) -> str:
    return text.lower().replace(" ", "").replace(".", "")


def _bad_link(rng: random.Random, brand: str) -> str:
    """A deceptive link of the kind used in phishing campaigns."""
    b = _slug(brand)
    lookalike = b.replace("o", "0", 1) if "o" in b else b.replace("i", "1", 1) if "i" in b else b + "s"
    word = rng.choice(["verify", "kyc", "secure", "update", "login", "support", "help", "refund", "billing"])
    path = rng.choice(["/login", "/verify", "/update.php", "/kyc", "/claim", "/account/confirm", "/pay"])
    kind = rng.randint(0, 4)
    scheme = rng.choice(["http://", "https://", ""])
    if kind == 0:
        return f"{scheme}{b}-{word}.{rng.choice(BAD_TLDS)}{path}"
    if kind == 1:
        return f"{scheme}{lookalike}-{word}.com{path}"
    if kind == 2:
        return f"http://{rng.randint(45, 212)}.{rng.randint(1, 254)}.{rng.randint(1, 254)}.{rng.randint(1, 254)}/{b}{path}"
    if kind == 3:
        return f"https://{rng.choice(SHORTENERS)}/{_token(rng)}"
    return f"{scheme}{word}-{b}-{_digits(rng, 2)}.{rng.choice(BAD_TLDS)}{path}"


def _bad_sender(rng: random.Random, brand: str) -> str:
    b = _slug(brand)
    return rng.choice([
        f"{b}.alerts{_digits(rng, 2)}@gmail.com",
        f"support@{b}-secure-mail.com",
        f"noreply@{b}-{rng.choice(['verify', 'service', 'care'])}.{rng.choice(BAD_TLDS)}",
        f"+91 {rng.choice('6789')}{_digits(rng, 9)}",
        f"{rng.choice(['security', 'helpdesk', 'admin'])}@{_token(rng, 5).lower()}.{rng.choice(BAD_TLDS)}",
    ])


def _fill(rng: random.Random, template: str) -> str:
    bank = rng.choice(BANKS)
    shop = rng.choice(SHOPS)
    courier = rng.choice(COURIERS)
    wallet = rng.choice(WALLETS)
    service = rng.choice(SERVICES)
    telco = rng.choice(TELCOS)
    values = {
        "name": rng.choice(NAMES),
        "bank": bank,
        "bankcode": BANK_CODES[bank],
        "bankdomain": BANK_DOMAINS[bank],
        "shop": shop,
        "shopdomain": SHOP_DOMAINS[shop],
        "courier": courier,
        "wallet": wallet,
        "service": service,
        "telco": telco,
        "city": rng.choice(CITIES),
        "course": rng.choice(COURSES),
        "product": rng.choice(PRODUCTS),
        "amount": _amount(rng),
        "small": _amount(rng, 9, 99),
        "big": _amount(rng, 25000, 900000),
        "otp": _digits(rng, 6),
        "acct": "XX" + _digits(rng, 4),
        "card": "XX" + _digits(rng, 4),
        "pct": str(rng.choice([30, 40, 50, 60, 70, 80, 90])),
        "hours": str(rng.choice([2, 6, 12, 24, 48])),
        "date": f"{rng.randint(1, 28):02d}-{rng.choice(['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'])}",
        "time": f"{rng.randint(1, 12)}:{rng.randint(0, 59):02d} {rng.choice(['AM', 'PM'])}",
        "order": f"{_digits(rng, 3)}-{_digits(rng, 7)}",
        "awb": rng.choice(["EZ", "RN", "BD", "DL"]) + _digits(rng, 9) + "IN",
        "ref": _digits(rng, 12),
        "phone": f"+91 {rng.choice('6789')}{_digits(rng, 9)}",
        "badlink_bank": _bad_link(rng, bank),
        "badlink_shop": _bad_link(rng, shop),
        "badlink_courier": _bad_link(rng, courier),
        "badlink_wallet": _bad_link(rng, wallet),
        "badlink_service": _bad_link(rng, service),
        "badlink_gov": _bad_link(rng, rng.choice(["incometax", "epfo", "uidai", "parivahan", "bescom"])),
        "badlink_telco": _bad_link(rng, telco),
        "short": f"https://{rng.choice(SHORTENERS)}/{_token(rng)}",
        "spamsite": f"{rng.choice(['https://', 'http://', 'www.', ''])}{rng.choice(SPAM_SITES)}/{rng.choice(['sale', 'offer', 'apply', 'buy', 'deal', 'join'])}",
        "optout": rng.choice(["Reply STOP to opt out.", "To unsubscribe click here.", "T&C apply.",
                              "Unsubscribe anytime.", "SMS STOP to 56161.", ""]),
    }
    return template.format(**values), values


# ---------------------------------------------------------------------------
# Message families: (family id, label, channel, sender template, [templates])
# Email templates start with "Subject: ...". SMS templates are one line.
# ---------------------------------------------------------------------------
PHISHING = [
    ("kyc_suspension", "sms", "{bad_bank}", [
        "Dear customer your {bank} account will be suspended today. Update your KYC immediately at {badlink_bank}",
        "{bank}: Your PAN is not linked. Account BLOCKED within {hours} hrs. Complete KYC now {badlink_bank}",
        "ALERT! Your {bank} netbanking is deactivated due to pending KYC. Click {badlink_bank} to reactivate",
    ]),
    ("otp_harvest_call", "sms", "{phone}", [
        "Hi this is {bank} customer care. To stop the unauthorised debit of {amount} please share the OTP you just received",
        "Your {bank} card reward points of {amount} will expire today. Tell us the OTP sent to your mobile to redeem them",
        "Dear user, a refund of {amount} is pending. Kindly reply with the 6 digit OTP to receive it in your account",
    ]),
    ("card_blocked_email", "email", "{bad_bank}", [
        "Subject: Your debit card has been temporarily blocked\nDear {name}, we noticed unusual activity on your {bank} card ending {card}. To restore access, verify your card number, expiry date and CVV at {badlink_bank} within {hours} hours or the card will be permanently closed.",
        "Subject: Important security notice\nDear valued customer, your {bank} card {card} has been restricted. Confirm your identity by entering your card details and ATM PIN here: {badlink_bank}. Failure to act will result in permanent suspension.",
    ]),
    ("parcel_fee", "sms", "{bad_courier}", [
        "{courier}: Your parcel {awb} is on hold due to incomplete address. Pay {small} redelivery fee at {badlink_courier}",
        "Your package could not be delivered. Update address and pay customs charge of {small} here {badlink_courier} or it will be returned",
        "{courier} notice: shipment {awb} awaiting payment of {small}. Confirm now {badlink_courier}",
    ]),
    ("electricity_cut", "sms", "{phone}", [
        "Dear consumer your electricity power will be disconnected tonight at 9.30 pm because your previous month bill was not updated. Please contact our officer {phone} immediately",
        "ELECTRICITY BOARD: Your connection will be cut today due to pending bill. Call electricity officer at {phone} and update now",
    ]),
    ("tax_refund", "email", "{bad_gov}", [
        "Subject: Income tax refund approved\nDear taxpayer, you are eligible for a refund of {amount}. To receive it, submit your bank account number and net banking password at {badlink_gov} within {hours} hours.",
        "Subject: Refund notification - action required\nThe Income Tax Department has processed your refund of {amount}. Your refund is on hold until you verify your account details here {badlink_gov}.",
    ]),
    ("lottery_claim", "sms", "{phone}", [
        "Congratulations! Your mobile number has won {big} in the {shop} lucky draw. To claim send your name, bank details and Aadhaar to {phone}",
        "CONGRATS {name}! You are the lucky winner of {big} and a car. Pay processing fee {small} to claim your prize {badlink_shop}",
        "You have won {big} in KBC lottery. Contact our manager on WhatsApp {phone} with your account details to receive the money",
    ]),
    ("password_expiry", "email", "{bad_service}", [
        "Subject: Your password expires today\nYour {service} password will expire in {hours} hours. Keep your current password by signing in here: {badlink_service}",
        "Subject: Mailbox storage full\nYour mailbox has exceeded its storage limit and new messages will be rejected. Validate your account now at {badlink_service} to increase storage for free.",
        "Subject: Unusual sign-in activity\nWe detected a sign-in to your {service} account from Russia. If this wasn't you, secure your account by verifying your password at {badlink_service}",
    ]),
    ("subscription_payment_fail", "email", "{bad_service}", [
        "Subject: Payment declined - update billing\nHi {name}, we couldn't process your {service} payment. Your membership will be cancelled unless you update your card details at {badlink_service}",
        "Subject: Your account is on hold\nYour {service} subscription is suspended due to a billing problem. Please re-enter your payment information within {hours} hours: {badlink_service}",
    ]),
    ("wallet_cashback_collect", "sms", "{bad_wallet}", [
        "{wallet}: You have received a cashback of {amount}. Enter your UPI PIN on {badlink_wallet} to receive the money in your account",
        "Congrats! {amount} cashback credited to your {wallet}. Scan the QR code and enter UPI PIN to claim {badlink_wallet}",
    ]),
    ("sim_upgrade", "sms", "{phone}", [
        "{telco}: Your SIM will be blocked in {hours} hours. To upgrade to 5G SIM free, share the OTP sent to you with our executive at {phone}",
        "Dear customer your {telco} eKYC is pending. Your number will be deactivated today. Download the app from {badlink_telco} and complete verification",
    ]),
    ("job_task_scam", "sms", "{phone}", [
        "Hello I am HR from a reputed company. Earn {amount} daily by liking YouTube videos. Part time work from home. Message me on WhatsApp {phone}",
        "Part time job offer: earn {amount} per day by completing simple online tasks. Registration fee only {small}. Join now {short}",
        "Hi {name}, your profile is selected for online job. Salary {amount} per week. Pay security deposit of {small} to start: {badlink_shop}",
    ]),
    ("ceo_gift_card", "email", "{bad_service}", [
        "Subject: Urgent request\nHi, I'm in a meeting and can't talk. I need you to buy 5 Amazon gift cards of {amount} each for a client. Send me the codes by email as soon as possible. Keep this confidential.",
        "Subject: Quick favour\nAre you at your desk? I need you to process an urgent wire transfer of {big} to a new vendor today. I will explain later, don't call me, reply here only.",
    ]),
    ("fake_invoice_attachment", "email", "{bad_service}", [
        "Subject: Invoice #{order} overdue\nPlease find the attached invoice. Payment of {amount} is overdue. Open the attached file Invoice_{order}.zip and enable macros to view the details.",
        "Subject: Shared document\n{name} has shared a secure document with you. Click here to view: {badlink_service}. You will need to sign in with your email password to open it.",
    ]),
    ("account_verify_social", "email", "{bad_service}", [
        "Subject: Copyright violation on your account\nYour {service} account will be deleted within {hours} hours for copyright infringement. If you think this is a mistake, submit an appeal and verify your login at {badlink_service}",
        "Subject: Get your verified badge\nCongratulations! Your {service} account is eligible for the blue badge. Confirm your username and password here: {badlink_service}",
    ]),
    ("aadhaar_pan_update", "sms", "{bad_gov}", [
        "Your PAN card will be deactivated today. Link your Aadhaar urgently using this link {badlink_gov}",
        "UIDAI: Your Aadhaar is suspended due to incomplete biometrics. Update details at {badlink_gov} to avoid penalty of {amount}",
    ]),
    ("fastag_traffic_fine", "sms", "{bad_gov}", [
        "Traffic e-challan of {small} issued for your vehicle. Pay within {hours} hours to avoid court case: {badlink_gov}",
        "Your FASTag KYC has expired and the tag will be blacklisted. Update KYC now {badlink_gov}",
    ]),
    ("loan_preapproved_fee", "sms", "{phone}", [
        "Your instant loan of {big} is approved without documents. Pay one time processing charge {small} to {phone} and get money in 10 minutes",
        "Pre-approved personal loan {big} @0% interest. Just share your Aadhaar, PAN and OTP for instant disbursal. Call {phone}",
    ]),
    ("crypto_doubling", "email", "{bad_service}", [
        "Subject: Double your Bitcoin in 24 hours\nSend any amount of BTC to our wallet and we will return double the amount instantly. Limited time event. Connect your wallet at {badlink_service}",
        "Subject: Your crypto wallet will be locked\nWe detected suspicious activity. Enter your 12-word recovery phrase at {badlink_service} to keep your funds safe.",
    ]),
    ("family_emergency", "sms", "{phone}", [
        "Hi Mum my phone broke, this is my new number. I need to pay a bill urgently, can you send {amount} to this account. I will explain later",
        "Hello uncle I am in hospital and lost my wallet, please send {amount} on {wallet} to {phone} urgently, don't tell anyone",
    ]),
    ("order_cancel_refund", "email", "{bad_shop}", [
        "Subject: Your order #{order} has been cancelled\nDear {name}, your {shop} order was cancelled due to a payment error. To receive your refund of {amount}, confirm your card details at {badlink_shop}",
        "Subject: Refund failed\nWe were unable to refund {amount} for order {order}. Please log in with your {shop} password and card number at {badlink_shop} to process the refund.",
    ]),
    ("scholarship_fee", "email", "{bad_gov}", [
        "Subject: National scholarship selected\nDear student, you are selected for a scholarship of {amount}. Pay a verification fee of {small} and submit your bank login details at {badlink_gov} to receive the amount.",
        "Subject: Scholarship disbursement pending\nYour scholarship of {amount} is pending. Share your account number, IFSC and the OTP you receive to our officer at {phone} to complete disbursement.",
    ]),
    ("remote_access_support", "sms", "{phone}", [
        "{bank} ALERT: To stop a suspicious transaction of {amount}, install AnyDesk from the Play Store and share the 9 digit code with our officer {phone}",
        "Your {wallet} account has a technical problem. Our support team will fix it. Download TeamViewer QuickSupport and share the ID with {phone}",
    ]),
    ("bank_login_alert_email", "email", "{bad_bank}", [
        "Subject: New device login detected\nDear {name}, a new device logged into your {bank} net banking. If this was not you, log in immediately at {badlink_bank} to cancel the session and verify your identity.",
        "Subject: Your {bank} account is restricted\nWe have restricted your online banking due to failed login attempts. Restore access by confirming your user ID, password and registered mobile at {badlink_bank}",
    ]),
    ("delivery_email_attach", "email", "{bad_courier}", [
        "Subject: Delivery failed - shipment {awb}\nWe attempted to deliver your package today. Download the attached shipping label (label_{awb}.html), print it and bring it to the nearest office. A redelivery fee of {small} applies.",
        "Subject: Customs duty payment required\nYour international parcel {awb} is held at customs. Pay the duty of {small} by card at {badlink_courier} or the parcel will be destroyed in {hours} hours.",
    ]),
    ("upi_request_receive", "sms", "{phone}", [
        "Sir I have sent {amount} to you by mistake on {wallet}. Please approve the request I sent and enter your UPI PIN to receive it back",
        "I am buying your item listed on OLX. I have sent a payment request of {amount} on {wallet}, just enter your PIN to receive the money",
    ]),
    ("insurance_bonus", "sms", "{phone}", [
        "Your LIC policy bonus of {big} is ready for release. Pay GST charge of {small} and share the OTP to {phone} to release funds today",
        "Dear policy holder, your insurance maturity amount {big} is pending. Update bank details at {badlink_gov} to avoid lapse",
    ]),
    ("gas_connection", "sms", "{phone}", [
        "Your LPG gas connection will be blocked as KYC is not updated. Call {phone} or update at {badlink_gov} today",
        "Dear consumer, your gas subsidy {amount} is pending. Share your bank account and OTP with {phone} to receive the subsidy",
    ]),
    ("shared_drive_login", "email", "{bad_service}", [
        "Subject: {name} shared 'Salary revision 2025.pdf' with you\nYou have received a document. Open it in your browser at {badlink_service} and sign in with your work email and password to view.",
        "Subject: Voicemail received\nYou have a new voice message (0:42). Listen to the message at {badlink_service}. Sign in with your Microsoft credentials to play.",
    ]),
    ("prize_survey", "email", "{bad_shop}", [
        "Subject: You have been selected!\nComplete our 30-second {shop} customer survey and receive an iPhone 16 for just {small}. Enter your card details for shipping at {badlink_shop}",
        "Subject: Loyalty reward waiting\nDear {shop} customer, a reward of {amount} is waiting. Claim before it expires in {hours} hours by entering your card details: {badlink_shop}",
    ]),
    ("electricity_email_bill", "email", "{bad_gov}", [
        "Subject: Final disconnection notice\nYour electricity bill of {amount} is unpaid. Power will be disconnected in {hours} hours. Pay immediately via {badlink_gov}",
        "Subject: Excess payment refund\nYou have paid your electricity bill twice. Claim a refund of {amount} by verifying your card at {badlink_gov}",
    ]),
    ("whatsapp_account_code", "sms", "{phone}", [
        "Hi it's me, I sent you a 6 digit code by mistake. Can you please forward it to me? It's urgent",
        "Hello, I accidentally used your number for my WhatsApp verification. Please send me the code you received, it was meant for me",
    ]),
    ("vtu_exam_fee", "email", "{bad_gov}", [
        "Subject: Exam registration cancelled\nDear student, your exam registration is cancelled due to unpaid fee. Pay {small} late fee immediately at {badlink_gov} to restore your hall ticket.",
        "Subject: Hall ticket blocked\nYour hall ticket has been blocked by the university. Verify your student login and pay penalty of {small} at {badlink_gov} within {hours} hours.",
    ]),
    ("fake_bank_sms_link", "sms", "{bad_bank}", [
        "{bank}: Rs {amount} debited from a/c {acct}. If not done by you, click {badlink_bank} to block the transaction",
        "Dear customer, your {bank} reward points worth {amount} expire today. Redeem now at {badlink_bank}",
    ]),
    ("amazon_account_locked", "email", "{bad_shop}", [
        "Subject: Your {shop} account has been locked\nWe locked your account because someone tried to sign in. To unlock it, verify your information at {badlink_shop}. If you do not verify within {hours} hours, the account will be closed.",
        "Subject: Problem with your order\nWe could not ship order {order} because your payment method was declined. Update your card at {badlink_shop} to avoid cancellation.",
    ]),
    ("investment_group", "sms", "{phone}", [
        "Join our VIP stock market WhatsApp group. Guaranteed 300% returns in one week. Deposit {amount} via {short} and start earning",
        "Exclusive IPO allotment for selected investors. Transfer {big} to our trading account today and get guaranteed listing gains. Contact {phone}",
    ]),
    ("police_threat", "sms", "{phone}", [
        "This is the cyber crime police. A case has been registered against your Aadhaar. Pay {big} fine immediately to avoid digital arrest. Call {phone}",
        "Customs department: a parcel in your name contains illegal items. To avoid arrest, transfer {big} for verification and stay on video call with officer {phone}",
    ]),
]

SPAM = [
    ("flash_sale", "sms", "{promo_sender}", [
        "MEGA SALE! Flat {pct}% OFF on {product}. Hurry, offer ends tonight! Shop now {spamsite} {optout}",
        "Biggest sale of the year!!! Up to {pct}% off on {product}. Limited stock. Visit {spamsite} {optout}",
        "Weekend bonanza: Buy 1 Get 1 FREE on {product}. Only at {spamsite} {optout}",
    ]),
    ("loan_offer_promo", "sms", "{promo_sender}", [
        "Get personal loan up to {big} at lowest interest. Minimal documents, quick approval. Apply {spamsite} {optout}",
        "Need cash? Instant loan offers from top lenders. Check your eligibility in 2 minutes {spamsite} {optout}",
    ]),
    ("weight_loss", "email", "{promo_sender}", [
        "Subject: Lose 10 kg in 30 days!\nOur 100% natural herbal formula burns fat while you sleep. Thousands of happy customers. Order today and get {pct}% off: {spamsite}. {optout}",
        "Subject: Doctors hate this trick\nDiscover the secret ingredient that melts belly fat. No diet, no exercise. Limited offer {spamsite}. {optout}",
    ]),
    ("newsletter_marketing", "email", "{promo_sender}", [
        "Subject: New arrivals just for you\nHi {name}, check out this week's trending {product} with up to {pct}% off. Free shipping on orders above {amount}. Browse the collection at {spamsite}. {optout}",
        "Subject: Your exclusive coupon inside\nUse code SAVE{pct} at checkout to get {pct}% off on {product}. Valid till Sunday. Shop now: {spamsite}. {optout}",
    ]),
    ("real_estate", "sms", "{promo_sender}", [
        "Luxury 2 & 3 BHK apartments in {city} starting {big}. Pre-launch offer, book site visit today. Call {phone} {optout}",
        "Own a villa plot near {city} airport. Easy EMI, clear title. Limited plots. Call {phone} {optout}",
    ]),
    ("seo_services", "email", "{promo_sender}", [
        "Subject: Rank your website on page 1 of Google\nHello, I was checking your website and noticed it is not ranking well. We offer affordable SEO packages starting at {small} per month. Reply for a free audit.",
        "Subject: Website redesign proposal\nDear business owner, we design modern mobile friendly websites at very low cost. Get a free quote today. Reply YES if interested.",
    ]),
    ("followers_growth", "sms", "{promo_sender}", [
        "Get 10K real Instagram followers in 24 hours! Packages from {small}. Order at {spamsite}",
        "Boost your YouTube channel! 1000 subscribers + 4000 watch hours guaranteed. Visit {spamsite} {optout}",
    ]),
    ("recharge_offer_bulk", "sms", "{promo_sender}", [
        "Recharge with {small} and get extra 2GB data daily for 28 days! Hurry, limited period offer. {optout}",
        "Special offer: unlimited calls + 1.5GB/day at just {small}. Recharge now through any app. {optout}",
    ]),
    ("astrology", "sms", "{promo_sender}", [
        "Love problem? Business loss? Get 100% solution in 3 days from famous astrologer. Call {phone} now",
        "Vastu dosh remedies at your home. Change your luck in 7 days! Visit {spamsite} or call {phone}",
    ]),
    ("casino_betting", "email", "{promo_sender}", [
        "Subject: Welcome bonus {pct}0% on first deposit\nPlay online casino and sports betting with instant withdrawal. Join today and get free spins at {spamsite}. 18+ only. {optout}",
        "Subject: Fantasy cricket mega contest\nWin up to {big} in today's match. Join with just {small} entry. Download the app at {spamsite}. {optout}",
    ]),
    ("webinar_course_promo", "email", "{promo_sender}", [
        "Subject: Become a data scientist in 60 days\nJoin our live bootcamp with placement assistance. Early bird discount {pct}% for the first 50 students. Register now at {spamsite}. {optout}",
        "Subject: FREE masterclass on stock trading\nLearn the strategy that made me a crorepati. Seats are filling fast. Save your seat: {spamsite}. {optout}",
    ]),
    ("pharmacy_spam", "email", "{promo_sender}", [
        "Subject: Cheap medicines without prescription\nBuy branded medicines at {pct}% discount. Discreet packaging, worldwide shipping. Order at {spamsite}. {optout}",
        "Subject: Men's health special offer\nBest prices on health supplements. No prescription needed. Fast delivery. {spamsite}. {optout}",
    ]),
    ("restaurant_promo", "sms", "{promo_sender}", [
        "Craving pizza? Get {pct}% off on all large pizzas today. Order on the app, use code PIZZA{pct}. {optout}",
        "Hungry? Free dessert with every order above {small} this weekend only. Order now! {optout}",
    ]),
    ("chain_message", "sms", "{phone}", [
        "Forward this message to 10 friends and your wishes will come true tonight. If you ignore it you will have bad luck for 7 years",
        "Govt is giving free 3 months recharge to all users. Forward this to 10 groups to activate yours {spamsite}",
    ]),
    ("credit_card_upsell", "sms", "{promo_sender}", [
        "You are eligible for a lifetime free credit card with {amount} welcome benefits. Apply online in 5 minutes {spamsite} {optout}",
        "Pre-qualified offer: premium credit card with airport lounge access. Apply today at {spamsite} {optout}",
    ]),
    ("fashion_promo", "email", "{promo_sender}", [
        "Subject: END OF SEASON SALE - {pct}% OFF\nDresses, kurtas, jeans and more. Prices slashed! Last 3 days. Shop the sale: {spamsite}. {optout}",
        "Subject: Hey {name}, you left something behind\nThe {product} in your wishlist are now {pct}% off! Grab them before they're gone: {spamsite}. {optout}",
    ]),
    ("travel_deal", "email", "{promo_sender}", [
        "Subject: Goa trip at {amount} only!\n3 nights 4 days package with hotel and breakfast. Book before Friday. {spamsite}. {optout}",
        "Subject: Flight sale - fares from {small}\nFly to 50+ destinations at unbelievable prices. Limited seats. Book now {spamsite}. {optout}",
    ]),
    ("survey_paid", "email", "{promo_sender}", [
        "Subject: Get paid for your opinion\nJoin thousands of members earning rewards by taking simple surveys. Sign up free at {spamsite}. {optout}",
        "Subject: Make money online from home\nNo experience needed. Start earning today with our proven system. Watch the free video: {spamsite}. {optout}",
    ]),
    ("political_bulk", "sms", "{promo_sender}", [
        "Vote for development! Join our rally in {city} this Sunday at 5 PM. Bring your family and friends.",
        "Grand public meeting in {city} on Saturday. Free transport available. Call {phone} for details.",
    ]),
    ("gym_promo", "sms", "{promo_sender}", [
        "New year offer at FitZone {city}: 12 months membership at {amount}, free personal training for first month. Call {phone} {optout}",
        "Join our yoga and zumba classes in {city}. First week FREE trial. Walk in today! {optout}",
    ]),
    ("electronics_clearance", "email", "{promo_sender}", [
        "Subject: Clearance sale on {product}!\nFactory outlet prices, {pct}% off MRP. Cash on delivery available. Stock is limited, order now at {spamsite}. {optout}",
        "Subject: Price drop alert\nThe {product} you might like just dropped to {amount}. Deal ends at midnight. {spamsite}. {optout}",
    ]),
    ("mlm_business", "sms", "{phone}", [
        "Be your own boss! Join our business network and earn passive income {amount} per month. Call {phone} for free seminar",
        "Earn from home with our wellness products business. Unlimited income opportunity. Message {phone}",
    ]),
    ("event_tickets", "email", "{promo_sender}", [
        "Subject: Last few tickets for the concert!\nDon't miss the biggest music night in {city}. Use code LIVE{pct} for {pct}% off. Book at {spamsite}. {optout}",
        "Subject: Comedy night this Saturday\nLaugh out loud with top comedians in {city}. Tickets from {small}. Book now {spamsite}. {optout}",
    ]),
    ("insurance_promo", "sms", "{promo_sender}", [
        "Secure your family with term insurance of 1 crore at just {small} per month. Get a free quote today {spamsite} {optout}",
        "Health insurance for your parents, no medical tests. Compare plans now at {spamsite} {optout}",
    ]),
    ("app_install_promo", "sms", "{promo_sender}", [
        "Download our app and get {small} free cash on sign up! Refer friends and earn more. {spamsite} {optout}",
        "Play quiz games and win paytm cash daily! Install now {spamsite} {optout}",
    ]),
    ("coaching_promo", "sms", "{promo_sender}", [
        "Admissions open for GATE / CAT coaching in {city}. Scholarship test on Sunday. Call {phone} {optout}",
        "Spoken English and IELTS classes, new batch from Monday in {city}. {pct}% fee discount for early registration. {optout}",
    ]),
    ("car_offer", "sms", "{promo_sender}", [
        "Year end offer! Benefits up to {amount} on new car bookings in {city}. Test drive at your doorstep. Call {phone} {optout}",
        "Exchange your old bike and get {amount} extra bonus on new scooter. Visit our showroom in {city} {optout}",
    ]),
    ("jewellery_promo", "email", "{promo_sender}", [
        "Subject: Gold rate dropped! Book now\nZero making charges on gold jewellery this festive season. Visit our {city} showroom or shop online {spamsite}. {optout}",
        "Subject: Diamond festival - {pct}% off\nExclusive diamond collection at special prices. Offer valid till this weekend. {spamsite}. {optout}",
    ]),
    ("home_services_promo", "sms", "{promo_sender}", [
        "AC service at just {small}! Deep cleaning + gas check. Book today, technician in 2 hours. {spamsite} {optout}",
        "Pest control for your home at {pct}% off. Safe and odourless. Call {phone} now. {optout}",
    ]),
    ("cosmetics_sample", "email", "{promo_sender}", [
        "Subject: Free sample for you!\nTry our new skin glow serum. Claim your free sample, just pay shipping. {spamsite}. {optout}",
        "Subject: Beauty box of the month\nGet 6 premium products worth {amount} for just {small}. Subscribe now at {spamsite}. {optout}",
    ]),
    ("matrimony_promo", "sms", "{promo_sender}", [
        "Find your perfect life partner! Register FREE on our matrimony site. 10 lakh+ profiles. {spamsite} {optout}",
        "Hundreds of verified profiles from your community. Upgrade to premium at {pct}% off today. {optout}",
    ]),
    ("crypto_signal_promo", "email", "{promo_sender}", [
        "Subject: Top 5 coins to buy this week\nOur expert analysts reveal the coins set to explode. Join the premium signals channel now: {spamsite}. {optout}",
        "Subject: Trading bot made 40% last month\nAutomate your trading with our AI bot. Free 7-day trial. {spamsite}. {optout}",
    ]),
]

SAFE = [
    ("otp_genuine", "sms", "{bankcode}", [
        "{otp} is your OTP for transaction of {amount} at {shop}. Valid for 5 minutes. Do not share this OTP with anyone. -{bank}",
        "Your one time password for {bank} net banking login is {otp}. Never share your OTP, PIN or CVV with anyone, bank staff will never ask for it.",
        "{otp} is the verification code for your {service} account. Don't share this code with anyone.",
    ]),
    ("debit_alert", "sms", "{bankcode}", [
        "{bank}: {amount} debited from A/c {acct} on {date} to UPI ref {ref}. Avl bal {big}. Not you? Call the number on the back of your card.",
        "A/c {acct} credited with {amount} on {date} by NEFT. Available balance {big}. -{bank}",
        "Your {bank} credit card {card} was used for {amount} at {shop} on {date}. If not done by you, block the card from the official app.",
    ]),
    ("order_shipped", "email", "orders@{shopdomain}", [
        "Subject: Your order #{order} has been shipped\nHi {name}, good news! Your {shop} order has been shipped and will arrive by {date}. You can track it from Your Orders in the app.",
        "Subject: Delivered: your {shop} package\nHi {name}, your package was delivered on {date}. We hope you enjoy your purchase. Rate your experience in the app.",
        "Subject: Order confirmation #{order}\nThank you for shopping with {shop}. Your order total is {amount}. We will let you know when it ships.",
    ]),
    ("courier_update", "sms", "{courierhdr}", [
        "{courier}: Shipment {awb} is out for delivery today. Delivery associate will call you before arriving.",
        "Your shipment {awb} from {shop} has been delivered. Thank you for choosing {courier}.",
        "{courier}: Your package {awb} will be delivered on {date} between 10 AM and 6 PM.",
    ]),
    ("friend_chat", "sms", "{phone}", [
        "Hey {name}, are we still meeting at the library at {time}? I'll bring the notes for {course}.",
        "Reached home safely. Thanks for dinner today, it was great catching up!",
        "Can you send me the photos from the trip when you get time? No hurry.",
    ]),
    ("family_chat", "sms", "{phone}", [
        "Amma said to buy milk and bread on your way back home. Also call grandpa tonight.",
        "Happy birthday {name}! Have a wonderful day. Party at home at 7, don't be late.",
        "Your train is at {time} tomorrow, keep the tickets ready. Dad will drop you at the station.",
    ]),
    ("college_notice", "email", "office@college.edu.in", [
        "Subject: Internal assessment schedule\nDear students, the second internal assessment for {course} will be held on {date} at {time} in Room 204. Bring your ID card.",
        "Subject: Lab record submission\nAll students must submit their {course} lab records to the department office by {date}. Late submissions will not be accepted.",
        "Subject: Guest lecture on cyber security\nThe department is organising a guest lecture on {date} at {time} in the seminar hall. Attendance is compulsory for final year students.",
    ]),
    ("work_email", "email", "{name_lower}@company.co.in", [
        "Subject: Minutes of today's meeting\nHi team, please find the minutes of today's project meeting below. Action items: finish the API review by {date} and update the test plan. Thanks, {name}",
        "Subject: Leave approved\nHi, your leave request for {date} has been approved. Please hand over pending tasks before you go. Regards, {name}",
        "Subject: Code review comments\nHi, I've added a few comments on your pull request. Mostly naming and one edge case in the parser. Let me know if you want to discuss.",
    ]),
    ("password_reset_requested", "email", "no-reply@accounts.{servicedomain}", [
        "Subject: Password reset request\nWe received a request to reset your {service} password. If you made this request, open the {service} app and follow the instructions. If you didn't, you can ignore this email and your password will stay the same.",
        "Subject: Your password was changed\nThe password for your {service} account was changed on {date}. If you did this, no action is needed. If not, secure your account from the official app settings.",
    ]),
    ("bill_receipt", "email", "billing@{servicedomain}", [
        "Subject: Payment received - thank you\nWe have received your payment of {amount} for your {service} subscription. Your next billing date is {date}. No action is required.",
        "Subject: Your monthly receipt\nHi {name}, this is your receipt for {amount} paid on {date}. You can download invoices anytime from your account page.",
    ]),
    ("appointment_reminder", "sms", "CLINIC", [
        "Reminder: Your appointment with Dr. Menon is on {date} at {time}. Please arrive 10 minutes early. Reply C to cancel.",
        "Your dental check-up is scheduled for {date} at {time}. Call the clinic if you need to reschedule.",
    ]),
    ("recharge_success", "sms", "{telco}", [
        "Recharge of {small} successful for your {telco} number. Validity till {date}. Thank you.",
        "Dear customer, your data pack has been activated. 1.5GB/day for 28 days. Check usage in the {telco} app.",
    ]),
    ("travel_booking", "email", "bookings@irctc.co.in", [
        "Subject: Booking confirmed - PNR {ref}\nYour ticket from {city} to Chennai on {date} is confirmed. Coach S4, berth 32. Carry a valid ID proof during the journey.",
        "Subject: Flight web check-in open\nHi {name}, web check-in for your flight on {date} is now open. Check in through the airline app to choose your seat.",
    ]),
    ("upi_received", "sms", "{walletcode}", [
        "You have received {amount} from {name} on {wallet}. UPI Ref {ref}. Balance is updated in your bank account.",
        "Payment of {amount} to {name} successful via {wallet}. UPI ref no {ref}.",
    ]),
    ("security_alert_genuine", "email", "no-reply@accounts.{servicedomain}", [
        "Subject: New sign-in on Windows\nHi {name}, your {service} account was just signed in to from a new Windows device in {city}. If this was you, you don't need to do anything. If not, review your activity in the app's security settings.",
        "Subject: Two-step verification turned on\nYou turned on 2-step verification for your {service} account. You'll now need a code when you sign in on a new device.",
    ]),
    ("newsletter_subscribed", "email", "newsletter@thehindu.co.in", [
        "Subject: Your morning briefing\nGood morning {name}. Today's top stories: monsoon update for {city}, new metro line opening, and the results of the state budget. Read more in the app.",
        "Subject: Weekly tech digest\nThis week: what's new in Python 3.13, a beginner's guide to Docker, and an interview with a startup founder from {city}.",
    ]),
    ("delivery_otp", "sms", "{courierhdr}", [
        "Your {shop} order will be delivered today. Share OTP {otp} with the delivery agent only at the time of delivery.",
        "Delivery OTP for shipment {awb} is {otp}. Please share it only after you receive the package.",
    ]),
    ("loan_emi_reminder_genuine", "sms", "{bankcode}", [
        "Dear customer, EMI of {amount} for loan a/c {acct} is due on {date}. Please maintain sufficient balance. Ignore if already paid. -{bank}",
        "Your credit card statement is generated. Total due {amount}, minimum due {small}, due date {date}. Pay via net banking or the {bank} app.",
    ]),
    ("event_invite_personal", "email", "{name_lower}@gmail.com", [
        "Subject: House warming invitation\nHi all, we're having a small house warming function on {date} at {time} at our new place in {city}. Would love to see you there! - {name}",
        "Subject: Reunion plan\nHey everyone, we're planning a school batch reunion in {city} next month. Please fill the poll in our group so we can fix a date.",
    ]),
    ("hr_interview", "email", "careers@company.co.in", [
        "Subject: Interview schedule\nDear {name}, thank you for applying. Your technical interview is scheduled on {date} at {time} at our {city} office. Please bring a copy of your resume and ID proof.",
        "Subject: Application received\nHi {name}, we have received your application for the Software Engineer Intern role. Our team will review it and get back to you within two weeks.",
    ]),
    ("govt_service_genuine", "sms", "{govhdr}", [
        "Your Aadhaar update request has been accepted. URN {ref}. Track status on the official UIDAI website.",
        "Your passport application has been submitted. Appointment at PSK {city} on {date} at {time}. Carry original documents.",
        "Your income tax return for AY 2025-26 has been successfully verified. Acknowledgement no {ref}.",
    ]),
    ("library_notice", "email", "library@college.edu.in", [
        "Subject: Book due reminder\nDear {name}, the book 'Introduction to Algorithms' borrowed by you is due on {date}. Please return or renew it at the library counter.",
        "Subject: New books in the library\nThe library has added new titles for {course}. Visit the reference section on the second floor.",
    ]),
    ("bank_genuine_info", "email", "alerts@{bankdomain}", [
        "Subject: Fraud awareness - stay safe\nDear customer, {bank} never asks for your OTP, PIN, CVV or password over phone, SMS or email. Do not click links from unknown senders. Report suspicious messages to the official helpline.",
        "Subject: Your e-statement for {date}\nDear {name}, your account statement is ready. View it by logging into net banking directly through our official app. This is an automated message, please do not reply.",
    ]),
    ("food_order_status", "sms", "ZOMATO", [
        "Your order from Paradise Biryani is on the way! Rider {name} will reach in 15 minutes.",
        "Your order has been delivered. Enjoy your meal! Rate your experience in the app.",
    ]),
    ("cab_ride", "sms", "UBER", [
        "Your ride is arriving in 3 min. Driver {name}, white Swift KA 19 {otp}. Share your ride OTP only with the driver after boarding.",
        "Thanks for riding with us, {name}. Your trip fare was {small}. Receipt has been sent to your email.",
    ]),
    ("electricity_bill_genuine", "sms", "BESCOM", [
        "Dear consumer, your electricity bill for {date} is {amount}. Due date {date}. Pay through the official app or any authorised counter.",
        "Payment of {amount} received for your electricity account. Thank you for paying on time.",
    ]),
    ("project_group", "sms", "{phone}", [
        "Bro I pushed the code to GitHub, please check the login module and the database part before tomorrow's review.",
        "Ma'am moved our project presentation to {date} at {time}. Let's finish the slides tonight.",
        "Did you understand the {course} assignment question 3? Let's discuss after class.",
    ]),
    ("subscription_renewal_genuine", "email", "billing@{servicedomain}", [
        "Subject: Your plan renews soon\nHi {name}, your {service} plan will renew on {date} for {amount} using the card on file. You can manage your plan anytime in account settings.",
        "Subject: Thanks for subscribing\nWelcome to {service}! Your subscription is active. Visit the help centre in the app if you have any questions.",
    ]),
    ("doctor_lab_report", "sms", "LABTST", [
        "Dear {name}, your blood test report is ready. Collect it from the lab or view it in the app using your registered mobile number.",
        "Sample collected successfully. Reports will be shared on {date} by evening.",
    ]),
    ("society_notice", "sms", "{phone}", [
        "Dear residents, water supply will be stopped tomorrow from 10 AM to 2 PM for tank cleaning. Please store water.",
        "Society maintenance for this month is {amount}. Please pay to the secretary by {date}. Thank you.",
    ]),
    ("github_notification", "email", "notifications@github.com", [
        "Subject: [{name}/project] New issue opened\n{name} opened a new issue: 'Login page crashes on empty password'. View it on GitHub.",
        "Subject: Your pull request was merged\nYour pull request 'Add unit tests for parser' was merged into main by {name}.",
    ]),
    ("bank_kyc_genuine", "email", "alerts@{bankdomain}", [
        "Subject: Periodic KYC update reminder\nDear customer, as per RBI guidelines your KYC is due for periodic update. Please visit your home branch with ID and address proof, or update through the official {bank} app. {bank} will never send you a link to update KYC.",
        "Subject: Changes to service charges\nDear customer, please note revised service charges effective from {date}. The full schedule is available at your branch and in the official app.",
    ]),
    ("sports_club", "email", "club@{city_lower}cricket.org", [
        "Subject: Practice session on Sunday\nHi players, practice session this Sunday at {time} at the college ground. Bring your own kit. Match against St. Joseph's next week.",
        "Subject: Tournament fixtures\nThe fixtures for the inter-college tournament are attached in the club notice board. Our first match is on {date}.",
    ]),
    ("cloud_storage_notice_genuine", "email", "no-reply@accounts.{servicedomain}", [
        "Subject: You're using 80% of your storage\nHi {name}, your {service} storage is almost full. You can free up space by deleting large files or view plans in the app.",
        "Subject: Your data export is ready\nThe data export you requested on {date} is ready to download from your account settings. The download is available for 7 days.",
    ]),
    ("landlord_rent", "sms", "{phone}", [
        "Hi {name}, rent for this month is due on the 5th. Please transfer to the same account as usual. Thanks.",
        "Plumber will come tomorrow at {time} to fix the kitchen tap. Please be at home.",
    ]),
    ("exam_result_genuine", "email", "exams@college.edu.in", [
        "Subject: Semester results published\nDear students, results of the odd semester examinations are published on the university website. Login with your USN to view them.",
        "Subject: Revaluation window\nApplications for revaluation are open till {date}. Apply through the student portal. Fee details are available on the notice board.",
    ]),
    ("pharmacy_order_genuine", "sms", "APOLLO", [
        "Your medicine order #{order} is packed and will be delivered by {date}. Keep your prescription ready.",
        "Reminder: Refill your monthly medicines. Reorder from the app in one tap.",
    ]),
]

SERVICE_DOMAINS = {"Netflix": "netflix.com", "Microsoft 365": "microsoft.com", "Apple ID": "apple.com",
                   "Instagram": "instagram.com", "LinkedIn": "linkedin.com", "Google": "google.com",
                   "Spotify": "spotify.com"}
COURIER_HEADERS = {"India Post": "INDPST", "Blue Dart": "BLUDRT", "Delhivery": "DLVERY",
                   "DTDC": "DTDCIN", "Ekart": "EKARTL"}
WALLET_CODES = {"Paytm": "PAYTMB", "PhonePe": "PHONPE", "Google Pay": "GPAYIN", "Amazon Pay": "AMZPAY"}
GOV_HEADERS = ["UIDAIG", "PSKIND", "ITDEFL"]
PROMO_SENDERS = ["VK-OFFERS", "AD-DEALZZ", "BZ-SHOPIN", "promo@mega-deals-hub.store",
                 "offers@shoppers-paradise.net", "TX-LOANZ", "news@fitlife-supplements.com",
                 "JM-SALEZZ", "hello@trendywatch-outlet.com", "marketing@growfollowers.app"]


def _render(rng: random.Random, template: str, sender_tpl: str) -> tuple[str, str]:
    """Fill a body template and a matching sender (same brand in both)."""
    body, v = _fill(rng, template)
    probe = random.Random(rng.random())
    sender = sender_tpl.format(
        bad_bank=_bad_sender(probe, v["bank"]), bad_shop=_bad_sender(probe, v["shop"]),
        bad_courier=_bad_sender(probe, v["courier"]), bad_wallet=_bad_sender(probe, v["wallet"]),
        bad_service=_bad_sender(probe, v["service"]),
        bad_gov=_bad_sender(probe, probe.choice(["incometax", "uidai", "parivahan", "university"])),
        bad_telco=_bad_sender(probe, v["telco"]),
        phone=v["phone"],
        promo_sender=probe.choice(PROMO_SENDERS),
        bankcode=probe.choice(["VM-", "AD-", "JD-", "BZ-"]) + v["bankcode"],
        bankdomain=v["bankdomain"], shopdomain=v["shopdomain"],
        servicedomain=SERVICE_DOMAINS[v["service"]],
        courierhdr=probe.choice(["VM-", "AX-"]) + COURIER_HEADERS[v["courier"]],
        walletcode="VM-" + WALLET_CODES[v["wallet"]], govhdr="VM-" + probe.choice(GOV_HEADERS),
        telco=probe.choice(["JIOINF", "AIRTEL", "VIINFO", "BSNLIN"]),
        name_lower=v["name"].lower(), city_lower=v["city"].lower(),
    )
    return body, sender


def build(seed: int = SEED, variants: int = VARIANTS_PER_FAMILY) -> list[dict]:
    rng = random.Random(seed)
    rows: list[dict] = []
    seen: set[str] = set()
    for label, families in (("phishing", PHISHING), ("spam", SPAM), ("safe", SAFE)):
        for family, channel, sender_tpl, templates in families:
            made, attempts = 0, 0
            while made < variants and attempts < variants * 10:
                template = templates[attempts % len(templates)]
                attempts += 1
                body, sender = _render(rng, template, sender_tpl)
                body = re.sub(r"[ \t]+", " ", body).strip()
                key = body.lower()
                if key in seen:
                    continue
                seen.add(key)
                rows.append({"channel": channel, "sender": sender, "text": body,
                             "label": label, "family": family})
                made += 1
    rng.shuffle(rows)
    for i, row in enumerate(rows, start=1):
        row["message_id"] = f"M{i:04d}"
    return rows


def main() -> None:
    rows = build()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["message_id", "channel", "sender", "text", "label", "family"])
        writer.writeheader()
        writer.writerows(rows)
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["label"]] = counts.get(r["label"], 0) + 1
    fams = len({r["family"] for r in rows})
    print(f"Wrote {len(rows)} messages from {fams} families to {OUT_PATH}: {counts}")


if __name__ == "__main__":
    main()
