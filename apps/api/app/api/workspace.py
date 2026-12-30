"""Admin-only planning. No outbound providers, workers or automatic delivery."""
import csv
from datetime import datetime, timezone
from io import StringIO
import re
from typing import Literal
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from app.api.leads import record_lead_activity, refresh_lead_score
from app.core.security import require_admin
from app.db.session import get_db
from app.models.campaign_plan import CampaignPlan
from app.models.lead import Lead
from app.models.organization import Organization
from app.services.intent_detection import detect_intent
from app.services.knowledge_retrieval import retrieve_knowledge

router = APIRouter(prefix="/api/organizations/{organization_id}/workspace", tags=["Planning"])


def admin(organization_id: UUID, user=Depends(require_admin)):
    if organization_id != user.organization_id:
        raise HTTPException(403, "Organization access denied")
    return user


class Form(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Permission(Form):
    channel: Literal["unknown", "blocked", "email", "whatsapp", "call"]
    reference: str = Field(default="", max_length=120)


class Plan(Form):
    name: str = Field(min_length=1, max_length=120)
    channel: Literal["email", "whatsapp", "call"]
    segment: Literal["new", "contacted", "qualified"]
    scheduled_at: AwareDatetime


class Import(Form):
    text: str = Field(min_length=1, max_length=60000)
    commit: bool = Field(strict=True)


class Example(Form):
    text: str = Field(min_length=1, max_length=500)


@router.post("/preview")
def preview(request: Example, user=Depends(admin), db: Session = Depends(get_db)):
    matches = retrieve_knowledge(db, user.organization_id, request.text, limit=1)
    return {
        "intent": detect_intent(request.text).primary_intent.intent,
        "match": matches[0].title if matches else None,
    }


@router.put("/permissions/{lead_id}")
def permission(lead_id: UUID, request: Permission, user=Depends(admin), db: Session = Depends(get_db)):
    lead = db.scalar(select(Lead).where(Lead.organization_id == user.organization_id,
                                        Lead.id == lead_id).with_for_update())
    if lead is None:
        raise HTTPException(404, "Lead unavailable")
    channel = request.channel
    if lead.contact_permission == "blocked" and channel != "blocked":
        raise HTTPException(409, "Suppression cannot be removed here")
    grant = channel not in ("unknown", "blocked")
    if grant and (not request.reference or not (lead.email if channel == "email" else lead.phone)):
        raise HTTPException(422, "Provide contact details and evidence")
    lead.contact_permission = channel
    lead.permission_reference = request.reference if grant else None
    record_lead_activity(db, user.organization_id, lead.id, user, "permission",
                         "Contact preference updated", {"permission": channel})
    db.commit()
    return {"saved": True}


@router.post("/plans", status_code=201)
def create_plan(request: Plan, user=Depends(admin), db: Session = Depends(get_db)):
    if request.scheduled_at <= datetime.now(timezone.utc):
        raise HTTPException(422, "Choose a future time")
    db.add(CampaignPlan(organization_id=user.organization_id, **request.model_dump()))
    db.commit()
    return {"saved": True}


@router.get("/plans")
def plans(page: int = Query(1, ge=1), limit: int = Query(20, ge=1, le=100),
          user=Depends(admin), db: Session = Depends(get_db)):
    org = user.organization_id
    scope = CampaignPlan.organization_id == org
    total = db.scalar(select(func.count()).select_from(CampaignPlan).where(scope))
    counts = {(s, c): n for s, c, n in db.execute(
        select(Lead.status, Lead.contact_permission, func.count()).where(
            Lead.organization_id == org, Lead.contact_permission.in_(("email", "whatsapp", "call")),
            Lead.permission_reference.is_not(None)).group_by(Lead.status, Lead.contact_permission))}
    items = db.scalars(select(CampaignPlan).where(scope).order_by(
        CampaignPlan.scheduled_at.desc(), CampaignPlan.id).limit(limit).offset((page-1)*limit))
    return {"total": total, "plans": [
        {"id": p.id, "name": p.name, "channel": p.channel, "segment": p.segment,
         "scheduled_at": p.scheduled_at, "cancelled": p.cancelled,
         "eligible": 0 if p.cancelled else counts.get((p.segment, p.channel), 0)} for p in items]}


@router.patch("/plans/{plan_id}/cancel")
def cancel(plan_id: UUID, user=Depends(admin), db: Session = Depends(get_db)):
    plan = db.scalar(select(CampaignPlan).where(CampaignPlan.organization_id == user.organization_id,
                                                CampaignPlan.id == plan_id))
    if plan is None:
        raise HTTPException(404, "Plan unavailable")
    plan.cancelled = True
    db.commit()
    return {"saved": True}


def parse_leads(text):
    reader = csv.reader(StringIO(text.lstrip("\ufeff"), newline=""), strict=True)
    entries, seen = [], set()
    allowed = {"name": 150, "phone": 30, "email": 255, "company": 150}
    try:
        fields = [x.strip().lower() for x in next(reader)]
        if "name" not in fields or len(fields) != len(set(fields)) or set(fields)-allowed.keys():
            raise ValueError
        for row in reader:
            if not row:
                continue
            if len(entries) >= 100:
                raise ValueError
            data = {k: v.strip() for k, v in zip(fields, row, strict=True)}
            if not data["name"] or any(len(v)>allowed[k] or re.search(r"[\x00-\x1f]", v)
                    or (k != "phone" and v.startswith(("=", "+", "-", "@"))) for k,v in data.items()):
                raise ValueError
            email = data.get("email", "").lower()
            phone = re.sub(r"[ ()-]", "", data.get("phone", ""))
            if not (email or phone) or (email and not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email)):
                raise ValueError
            if phone and not re.fullmatch(r"\+?[0-9]{7,15}", phone):
                raise ValueError
            keys = {v for v in (phone, email) if v}
            if seen & keys:
                raise ValueError
            seen.update(keys)
            entries.append(dict(data, email=email or None, phone=phone or None))
        if not entries:
            raise ValueError
    except (ValueError, StopIteration, csv.Error):
        raise HTTPException(422, "Invalid CSV header, row or duplicate contact") from None
    return entries


@router.post("/import")
def import_leads(request: Import, user=Depends(admin), db: Session = Depends(get_db)):
    rows = parse_leads(request.text)
    if request.commit:
        # Serialize concurrent imports in the same organization before rechecking duplicates.
        db.execute(select(Organization.id).where(
            Organization.id == user.organization_id).with_for_update()).scalar_one()
    emails = [r["email"] for r in rows if r["email"]]
    phones = [r["phone"] for r in rows if r["phone"]]
    if db.scalar(select(Lead.id).where(Lead.organization_id == user.organization_id,
            or_(func.lower(Lead.email).in_(emails), Lead.phone.in_(phones))).limit(1)):
        raise HTTPException(409, "Contact already present")
    if request.commit:
        for row in rows:
            lead = Lead(**row, organization_id=user.organization_id, source="csv", status="new")
            refresh_lead_score(lead)
            db.add(lead)
            db.flush()
            record_lead_activity(db, user.organization_id, lead.id, user, "created", "Imported from CSV")
        db.commit()
    return {"count": len(rows), "saved": request.commit}
