"""Mock backend for the Atlas Admissions & Fee Helpdesk. All data is fictional. State lives in memory for one run."""
import itertools, re

_APPLICATIONS = {
    "APP1001": {"name": "Priya Sharma", "program": "B.Tech CSE", "status": "Seat Offered - Confirmation Fee Pending", "offer_days_left": 4, "confirmation_fee_paid": 0, "days_to_classes": 45},
    "APP1002": {"name": "Rohan Patil", "program": "BBA", "status": "Application Under Review", "submitted_days_ago": 2, "days_to_classes": 45},
    "APP1003": {"name": "Aman Verma", "program": "MBA", "status": "Documents Pending", "pending_documents": ["Final-year graduation marksheet", "Passport-size photograph"], "days_to_classes": 45},
    "APP1004": {"name": "Sneha Kulkarni", "program": "B.Tech AI & Data Science", "status": "Seat Confirmed", "confirmation_fee_paid": 25000, "days_to_classes": 20},
    "APP1005": {"name": "Karan Mehta", "program": "BCA", "status": "Withdrawn", "confirmation_fee_paid": 25000},
    "APP1006": {"name": "Divya Nair", "program": "B.Tech CSE", "status": "Seat Confirmed", "confirmation_fee_paid": 25000, "days_to_classes": 5},
}
_REFUNDS = {"APP1005": {"amount_inr": 20000, "status": "Processing", "initiated_working_days_ago": 6, "mode": "Original payment source"}}
_SEATS = {"B.Tech CSE": {"seats": 0, "waitlist": 12}, "B.Tech AI & Data Science": {"seats": 7, "waitlist": 0},
          "BBA": {"seats": 22, "waitlist": 0}, "BCA": {"seats": 15, "waitlist": 0}, "MBA": {"seats": 3, "waitlist": 0}}
_ALIASES = {"btechcse": "B.Tech CSE", "cse": "B.Tech CSE", "btechaids": "B.Tech AI & Data Science", "btechai": "B.Tech AI & Data Science",
            "btechaianddatascience": "B.Tech AI & Data Science", "aids": "B.Tech AI & Data Science"}
_TICKETS = {"TKT-5001": {"status": "Open", "assigned_to": "Fee Desk", "category": "Fee", "created_days_ago": 2},
            "TKT-5002": {"status": "Resolved", "assigned_to": "Admissions Desk", "category": "Application", "created_days_ago": 9}}
_counter = itertools.count(5101)

def _norm(s): return re.sub(r"[^a-z0-9]", "", str(s).lower())

def check_application_status(application_id: str) -> dict:
    a = _APPLICATIONS.get(str(application_id).strip().upper())
    if not a: return {"found": False, "message": f"No application found with ID {application_id}."}
    return {"found": True, "application_id": str(application_id).strip().upper(), **a}

def check_fee_refund_status(application_id: str) -> dict:
    aid = str(application_id).strip().upper()
    if aid not in _APPLICATIONS: return {"found": False, "message": f"No application found with ID {application_id}."}
    r = _REFUNDS.get(aid)
    if not r: return {"found": True, "application_id": aid, "refund_requested": False, "message": "No refund request on record."}
    return {"found": True, "application_id": aid, "refund_requested": True, **r}

def check_seat_availability(program: str) -> dict:
    key = _norm(program)
    name = _ALIASES.get(key) or next((n for n in _SEATS if _norm(n) == key), None)
    if not name: return {"found": False, "message": f"Programme '{program}' is not offered / not found."}
    return {"found": True, "program": name, **_SEATS[name]}

def withdraw_application(application_id: str, reason: str = "") -> dict:
    aid = str(application_id).strip().upper(); a = _APPLICATIONS.get(aid)
    if not a: return {"success": False, "message": f"No application found with ID {application_id}."}
    if a["status"] == "Withdrawn": return {"success": False, "message": "Application is already withdrawn."}
    a["status"] = "Withdrawn"
    return {"success": True, "application_id": aid, "confirmation_fee_paid": a.get("confirmation_fee_paid", 0),
            "message": "Withdrawal recorded. Any refund is calculated per the refund policy and processed after verification."}

def raise_ticket(category: str, description: str, application_id: str = None) -> dict:
    tid = f"TKT-{next(_counter)}"
    team = "Fee Desk" if "fee" in str(category).lower() or "refund" in str(category).lower() else "Admissions Desk"
    _TICKETS[tid] = {"status": "Open", "assigned_to": team, "category": category, "created_days_ago": 0}
    return {"success": True, "ticket_id": tid, "status": "Open", "assigned_to": team, "expected_response": "1 working day"}

def get_ticket_status(ticket_id: str) -> dict:
    t = _TICKETS.get(str(ticket_id).strip().upper())
    if not t: return {"found": False, "message": f"No ticket found with ID {ticket_id}."}
    return {"found": True, "ticket_id": str(ticket_id).strip().upper(), **t}
