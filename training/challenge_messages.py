"""Hand-written challenge set (corpus/challenge_set.csv).

These 48 messages were written separately from the corpus templates, in a
different style, to test the complete agent on wording it has never seen.
They include deliberately hard cases: genuine messages that mention OTPs or
urgency, phishing without links, and spam that looks like a scam.

Run:  python -m training.challenge_messages
"""
from __future__ import annotations

import csv

import settings

MESSAGES = [
    # ---- phishing ---------------------------------------------------------
    ("sms", "+91 7012345678", "Hello sir, I am calling from your bank's head office. Your debit card is getting expired tonight, kindly tell me the 16 digit number and CVV for renewal", "phishing"),
    ("sms", "VK-NOTICE", "Your Paytm KYC is expired. Wallet balance will be frozen in 30 minutes. Complete verification: http://paytm-kyc-help.online", "phishing"),
    ("email", "security@micr0soft-support.com", "Subject: Action needed: unusual sign-in\nWe blocked a sign-in attempt to your Outlook account. Confirm your password within 24 hours at https://micr0soft-support.com/verify or your account will be locked.", "phishing"),
    ("sms", "+91 9123456780", "Bro I'm stuck at the airport, phone dying. Send 5000 to this GPay number urgently, will return tomorrow, don't tell mom", "phishing"),
    ("email", "hr.recruitment.desk@gmail.com", "Subject: Offer letter - Data Entry Executive\nCongratulations! You have been shortlisted. To receive your offer letter, deposit the refundable registration fee of Rs 2,500 to the account below and send the receipt.", "phishing"),
    ("sms", "AX-DOTGOV", "Your mobile number will be disconnected within 2 hours by the Department of Telecom. Press 9 or call 8899776655 to talk to an officer", "phishing"),
    ("email", "no-reply@netflix-account-update.info", "Subject: We're having trouble with your payment\nYour Netflix membership is on hold. Restart your membership by updating your payment details: http://netflix-account-update.info/billing", "phishing"),
    ("sms", "+91 8800112233", "You have a pending electricity refund of Rs 1,450. To get it today install the 'Bill Update' app from bit.ly/elec-refund and enter your card details", "phishing"),
    ("email", "it-helpdesk@college-portal-login.xyz", "Subject: Student email quota exceeded\nDear student, your university mailbox is full. Re-validate your account with your username and password at http://college-portal-login.xyz/quota to avoid losing emails.", "phishing"),
    ("sms", "+91 9988776655", "I sent you Rs 3000 by mistake on PhonePe. Please check and accept the request I sent, you will have to enter your PIN to receive it", "phishing"),
    ("email", "ceo@company-mail.co", "Subject: Confidential\nI need a favour today. Purchase three Apple gift cards worth Rs 10,000 each and email me the codes. Do not discuss this with anyone in the office.", "phishing"),
    ("sms", "JD-AMZNIN", "Amazon: Your account has been locked due to suspicious purchase of iPhone 15. If not you, verify now at amzn-secure-check.top/verify", "phishing"),
    ("sms", "+91 7766554433", "FedEx: A parcel with drugs and fake passports was found in your name. Mumbai cyber police will call you. Stay on the call and do not disconnect or you will be arrested", "phishing"),
    ("email", "wallet-support@metamask-recovery.site", "Subject: Wallet sync error\nYour wallet failed to sync with the network. Restore it by entering your 12-word recovery phrase at https://metamask-recovery.site/restore", "phishing"),
    ("sms", "+91 6655443322", "Telegram task job: rate hotels on Google, earn 200 per review, 3000 daily guaranteed. Message our HR on telegram", "phishing"),
    ("sms", "+91 9090909090", "Hello, this is customer support. To cancel the Rs 49,999 order placed from your account please install AnyDesk and read me the code", "phishing"),
    # ---- spam -------------------------------------------------------------
    ("sms", "BX-SHOPRS", "Diwali dhamaka! Upto 70% off on home decor, lights and gifts. Free delivery above Rs 499. Shop now at www.festive-store.shop T&C apply", "spam"),
    ("email", "news@supplementzone.store", "Subject: Get shredded in 6 weeks\nOur bestselling fat burner is back in stock. Order 2 get 1 free. Hurry, limited stock! Unsubscribe here.", "spam"),
    ("sms", "VM-LOANKR", "Pre approved credit line up to 2 lakh for you. Low interest, instant disbursal. Apply at loanwala.in/apply. SMS STOP to opt out", "spam"),
    ("email", "marketing@webgrowth-agency.net", "Subject: More customers for your business\nHi there, we help small businesses get more leads with Facebook ads. Book a free 15-minute call this week. Reply NO to stop hearing from us.", "spam"),
    ("sms", "AD-MOVIEZ", "Watch the new blockbuster at just Rs 99! Book tickets on our app with code MOVIE99. Offer for today only", "spam"),
    ("sms", "+91 9445566778", "Gold loan at 0.75% per month, doorstep service, same day cash. Call 9445566778", "spam"),
    ("email", "deals@travel-saver-club.com", "Subject: Last minute Bali deals!!!\nFlights + 5 star hotel from Rs 39,999. Prices go up at midnight. Book now. To unsubscribe click here.", "spam"),
    ("sms", "TM-COURSE", "Learn Python + AI in 30 days. 100% placement support. Batch starts Monday, 50% discount for first 20 students. Call now", "spam"),
    ("email", "promo@luckyspin-casino.club", "Subject: 200 free spins waiting\nYour welcome bonus is waiting. Deposit today and double your first deposit. Play responsibly. 18+. Unsubscribe.", "spam"),
    ("sms", "VK-HAIRCL", "Hair fall? Try our ayurvedic oil, results in 15 days or money back. Order on WhatsApp. Reply STOP to unsubscribe", "spam"),
    ("email", "offers@electro-mart.store", "Subject: Smartphone mega exchange days\nExchange your old phone and get extra Rs 5,000 off. No cost EMI available. Shop the offers now. Unsubscribe anytime.", "spam"),
    ("sms", "BZ-REALTY", "Premium plots near the new ring road. Booking amount only Rs 1 lakh. Site visit with free lunch this Sunday. Call 9000011111", "spam"),
    ("email", "team@followerboost.app", "Subject: Go viral on Instagram\nGet 5000 real followers and 10K likes for just Rs 299. Fast delivery, no password needed. Opt out anytime.", "spam"),
    ("sms", "VM-PIZZAS", "Pizza Fest! Any 2 medium pizzas at Rs 399. Valid till Sunday. Order now. T&C apply", "spam"),
    # ---- safe -------------------------------------------------------------
    ("sms", "VM-ICICIB", "Rs 2,450.00 spent on ICICI Bank Card XX9012 at SWIGGY on 03-Dec. Avl Limit: Rs 87,550. If not you, call 18002662 or SMS BLOCK 9012 to 9215676766", "safe"),
    ("sms", "AD-HDFCBK", "OTP for your HDFC Bank NetBanking login is 553201. Valid for 3 mins. Do not share this OTP with anyone, including bank staff.", "safe"),
    ("email", "no-reply@accounts.google.com", "Subject: Security alert\nA new sign-in on Android. We noticed a new sign-in to your Google Account on a Pixel device. If this was you, you don't need to do anything. If not, we'll help you secure your account.", "safe"),
    ("sms", "+91 9876501234", "Hey, class is cancelled tomorrow, sir is out of station. Pass it on to the others.", "safe"),
    ("email", "placements@college.edu.in", "Subject: Campus drive - Infosys\nDear final year students, Infosys will visit the campus on 12 December. Eligible students must register on the placement portal by Friday. Carry two copies of your resume.", "safe"),
    ("sms", "VM-DLVERY", "Your Delhivery shipment from Flipkart is out for delivery. OTP 4821 to be shared with our delivery partner only at the time of delivery.", "safe"),
    ("sms", "+91 9567812345", "Mom, I reached the hostel. Will call you after dinner. Don't worry.", "safe"),
    ("email", "billing@spotify.com", "Subject: Your receipt from Spotify\nThanks for your payment of Rs 119 for Spotify Premium Individual. Your next payment is due on 5 January.", "safe"),
    ("sms", "JM-SBIINB", "Dear Customer, your a/c no. XX4410 is debited by Rs 15,000.00 on 02Dec25 transfer to RAHUL K. Not you? Call 1800111109 -SBI", "safe"),
    ("email", "anjali.r@company.co.in", "Subject: Reminder - sprint demo at 3 pm\nHi all, quick reminder that the sprint demo is today at 3 pm in the main conference room. Please have your features deployed to staging by 1 pm.", "safe"),
    ("sms", "BESCOM", "Dear consumer, power supply will be interrupted in your area on 07-Dec from 10:00 to 16:00 due to maintenance work. Inconvenience regretted.", "safe"),
    ("email", "notifications@github.com", "Subject: [scamsense] CI failed on main\nThe workflow 'tests' failed for commit 3f2a1c. View the logs on GitHub to see which test failed.", "safe"),
    ("sms", "+91 9845098450", "Urgent: lab internals moved to tomorrow 9 am, bring your record book. Prof said no extensions.", "safe"),
    ("email", "support@irctc.co.in", "Subject: Refund processed for PNR 4521367890\nYour refund of Rs 1,240 for the cancelled ticket has been processed and will reach your original payment method in 3-5 working days.", "safe"),
    ("sms", "VM-AIRTEL", "Your Airtel bill of Rs 499 is due on 10-Dec. Pay using the Airtel Thanks app. Ignore if already paid.", "safe"),
    ("sms", "+91 9746011223", "Can you share the notes for module 4? I missed class yesterday. Thanks da", "safe"),
    ("email", "alerts@hdfcbank.com", "Subject: Beware of KYC fraud\nDear customer, fraudsters are sending fake KYC update links. HDFC Bank never asks for your OTP, PIN or password. Always use the official app.", "safe"),
    ("sms", "VM-UIDAIG", "Your Aadhaar was used for authentication on 04-Dec at 11:32. If not done by you, lock your biometrics on the official UIDAI website or mAadhaar app.", "safe"),
]


def main() -> None:
    settings.CHALLENGE_FILE.parent.mkdir(parents=True, exist_ok=True)
    with settings.CHALLENGE_FILE.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["channel", "sender", "text", "label"])
        w.writerows(MESSAGES)
    print(f"Wrote {len(MESSAGES)} challenge messages to {settings.CHALLENGE_FILE}")


if __name__ == "__main__":
    main()
