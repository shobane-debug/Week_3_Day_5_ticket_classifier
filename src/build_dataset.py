"""Build a synthetic customer-support ticket dataset (text, category, priority).

Why synthetic? No public dataset could be downloaded in the build environment,
so tickets are composed from many hand-written phrase pools with typos, noise,
cross-category vocabulary overlap, label noise and a few deliberate duplicates.
To use a real public dataset instead, see README ("Using a real dataset").

Usage: python src/build_dataset.py --n 1200 --seed 42
"""
import argparse
import random
import pandas as pd

OPENERS = ["", "", "hi,", "hello,", "hi team,", "good morning,", "hey,", "dear support,",
           "to whom it may concern,", "hello support,"]
CLOSERS = ["", "", "thanks", "please help", "thank you", "regards", "please advise",
           "looking forward to your reply", "can someone look into this?", "appreciate the help"]

# category -> list of issue sentences
ISSUES = {
    "Billing": [
        "i was charged twice for my subscription this month",
        "there is an unknown charge on my credit card from your company",
        "i need a refund for the order i cancelled last week",
        "my invoice shows the wrong amount",
        "i was billed after i cancelled my plan",
        "the promo code was not applied and i paid the full price",
        "can you send me a copy of my receipt for last month",
        "my payment failed but the money was deducted from my bank",
        "i want to update the credit card on my billing profile",
        "why was i charged a late fee when i paid on time",
        "the tax on my invoice looks incorrect",
        "i upgraded my plan and got charged the full amount instead of prorated",
        "i cannot access my invoice from the billing page",
        "please change my billing cycle from monthly to yearly",
    ],
    "Technical": [
        "the app crashes every time i open the dashboard",
        "i keep getting error 500 when i upload a file",
        "the website is very slow and pages time out",
        "the mobile app freezes after the latest update",
        "i cannot connect to the server and the page keeps loading",
        "the export to csv feature is not working",
        "notifications are not arriving on my phone",
        "the api returns a 403 error for valid requests",
        "the search bar shows no results even for items that exist",
        "i see a blank white screen after i click the login button",
        "the sync between my devices stopped working",
        "the page layout is broken on my browser",
        "the integration with my calendar keeps disconnecting",
        "i cannot access the reports page, it shows an error",
    ],
    "Account": [
        "i forgot my password and the reset email never arrives",
        "i want to change the email address on my account",
        "my account was locked after too many login attempts",
        "please delete my account and all my personal data",
        "i cannot log in even with the correct password",
        "how do i enable two factor authentication",
        "i think someone else accessed my account without permission",
        "i need to add a new user to our team account",
        "please merge my two accounts into one",
        "i want to change the name on my profile",
        "my verification code is not working",
        "i cannot access my account settings page",
        "please transfer the account ownership to my colleague",
    ],
    "Shipping": [
        "my order has not arrived and the tracking has not updated for a week",
        "i received the wrong item in my package",
        "the package arrived damaged",
        "my delivery is late and i need it urgently for an event",
        "the tracking number does not work",
        "can i change the delivery address for my order",
        "the courier marked my parcel as delivered but i never got it",
        "part of my order is missing from the box",
        "how long does international delivery take",
        "i want to return an item i received yesterday",
        "my order status is stuck on processing",
    ],
    "General": [
        "do you have a student discount",
        "what are your customer support working hours",
        "i would like to give some feedback about your service",
        "can you tell me if your product is available in my country",
        "how can i contact the sales team",
        "i have a suggestion for a new feature",
        "do you offer a free trial for the premium plan",
        "where can i find the user guide",
        "i want to know more about your enterprise plans",
        "can i get a demo of your product",
    ],
}

# urgency phrases by tier
URGENT = {
    "High": ["this is urgent", "i need this fixed immediately", "this is blocking my whole team",
             "i am losing money every hour", "please respond asap", "critical issue for us",
             "this is an emergency", "our customers are affected", "it has been down since morning"],
    "Medium": ["it is quite annoying", "i would appreciate a quick fix", "this has been happening for a few days",
               "please look into it soon", "this is affecting my work a bit", "i have tried twice already"],
    "Low": ["no rush", "whenever you get a chance", "just wondering", "not urgent at all",
            "it is a minor thing", "just curious", "when you have time"],
}
# base priority distribution per category (High, Medium, Low)
PRIO_PROBS = {
    "Billing": (0.40, 0.40, 0.20),
    "Technical": (0.40, 0.40, 0.20),
    "Account": (0.30, 0.45, 0.25),
    "Shipping": (0.25, 0.45, 0.30),
    "General": (0.03, 0.17, 0.80),
}
CAT_WEIGHTS = {"Billing": 0.22, "Technical": 0.27, "Account": 0.22, "Shipping": 0.17, "General": 0.12}


def typo(text, rng, p=0.08):
    words = text.split()
    for i, w in enumerate(words):
        if len(w) > 4 and rng.random() < p:
            j = rng.randrange(1, len(w) - 1)
            w = w[:j] + w[j + 1] + w[j] + w[j + 2:]  # swap two letters
            words[i] = w
    return " ".join(words)


def make_ticket(rng):
    cat = rng.choices(list(CAT_WEIGHTS), weights=CAT_WEIGHTS.values())[0]
    prio = rng.choices(["High", "Medium", "Low"], weights=PRIO_PROBS[cat])[0]
    parts = [rng.choice(OPENERS), rng.choice(ISSUES[cat])]
    # 12% of tickets mention a second issue from another category (hard cases)
    if rng.random() < 0.12:
        other = rng.choice([c for c in ISSUES if c != cat])
        parts.append("also " + rng.choice(ISSUES[other]))
    # urgency phrase matches the priority 80% of the time (label/text noise)
    tier = prio if rng.random() < 0.80 else rng.choice(["High", "Medium", "Low"])
    if rng.random() < 0.85:
        parts.append(rng.choice(URGENT[tier]))
    parts.append(rng.choice(CLOSERS))
    text = " ".join(p for p in parts if p)
    if rng.random() < 0.5:
        text = text.capitalize()
    text = typo(text, rng)
    if rng.random() < 0.15:
        text = text.upper()
    return text, cat, prio


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data/raw/tickets_raw.csv")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    rows = [make_ticket(rng) for _ in range(a.n)]
    df = pd.DataFrame(rows, columns=["text", "category", "priority"])
    # add some exact duplicates + whitespace-variant duplicates so cleaning has work to do
    dups = df.sample(30, random_state=a.seed).copy()
    dups["text"] = dups["text"].apply(lambda t: "  " + t + " ")
    df = pd.concat([df, dups, df.sample(20, random_state=1)], ignore_index=True)
    df = df.sample(frac=1, random_state=a.seed).reset_index(drop=True)
    df.to_csv(a.out, index=False)
    print(f"Wrote {len(df)} raw tickets to {a.out}")


if __name__ == "__main__":
    main()
