"""Cached, shared objects for the Streamlit app."""
from __future__ import annotations

import json

import streamlit as st

import settings
from core.agent import ScamSenseAgent

# (label, sender, message) used by the "Try an example" picker and demo loader.
EXAMPLES = [
    ("Bank KYC threat (SMS)", "+91 9812345670",
     "Dear customer, your SBI YONO account will be blocked today. Update your PAN and KYC immediately: http://sbi-yono-kyc.top/login"),
    ("Genuine OTP (SMS)", "VM-HDFCBK",
     "394120 is your OTP for a transaction of Rs 2,499 at Flipkart. Valid for 5 minutes. Do not share this OTP with anyone. -HDFC Bank"),
    ("Delivery fee scam (SMS)", "+91 7708123456",
     "India Post: your parcel is held at the warehouse due to an incomplete address. Pay Rs 25 redelivery fee within 12 hours: https://bit.ly/3Ip0stX"),
    ("Promotional offer (SMS)", "AD-SHOPZZ",
     "MEGA SALE!!! Flat 60% OFF on sneakers and sports shoes. Limited stock, offer ends tonight. Shop at www.sneaker-outlet.store/sale Reply STOP to opt out"),
    ("Password phishing (email)", "it-support@micros0ft-helpdesk.com",
     "Subject: Your mailbox will be deactivated\nDear user, your Microsoft 365 mailbox has exceeded its limit and will be deactivated within 24 hours. Verify your password here to keep your account: https://micros0ft-helpdesk.com/verify"),
    ("College notice (email)", "office@college.edu.in",
     "Subject: Mini project review schedule\nDear students, the second mini project review will be held on Monday at 10 AM in the CSE seminar hall. Bring your project report and a working demo."),
    ("CEO gift-card request (email)", "md.office.desk@gmail.com",
     "Subject: Quick task\nAre you free? I need you to buy 4 Google Play gift cards of Rs 5,000 each for a client meeting. Send me the codes here. Keep this confidential, I'm in a meeting."),
    ("UPI 'receive money' trick (SMS)", "+91 9001234567",
     "Hello sir I sent Rs 4,000 to your number by mistake on PhonePe. Please accept the request I sent and enter your UPI PIN to receive it back. Urgent please"),
    ("Newsletter (email)", "deals@gadget-weekly.store",
     "Subject: This week's gadget deals\nHi, check out 40% off on wireless earbuds and smart watches this week only. Free shipping above Rs 999. Use code GADGET40. Unsubscribe anytime."),
    ("Friend's message (SMS)", "+91 9447012345",
     "Hey, are you coming to the library at 4? I have the DBMS notes, we can go through normalisation together."),
    ("Fake job offer (SMS)", "+91 6300112233",
     "Part time job: earn Rs 3,000 daily by liking YouTube videos. Work from home, guaranteed income. Registration fee only Rs 199. WhatsApp 6300112233"),
    ("Remote access scam (SMS)", "+91 8899001122",
     "ICICI Bank alert: suspicious transaction of Rs 49,999 detected. To stop it, install AnyDesk and share the 9 digit code with our officer on 8899001122"),
]


@st.cache_resource(show_spinner="Loading the ScamSense model…")
def _agent(db_path: str) -> ScamSenseAgent:
    return ScamSenseAgent(db_path=db_path)


def agent() -> ScamSenseAgent:
    return _agent(str(settings.DATABASE_FILE))


def metrics() -> dict | None:
    if settings.REPORT_FILE.exists():
        return json.loads(settings.REPORT_FILE.read_text())
    return None
