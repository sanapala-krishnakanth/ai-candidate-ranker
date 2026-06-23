import json
from datetime import datetime

def get_total_experience(candidate):
    # 1. Check inside the 'profile' object for years of experience
    profile = candidate.get("profile", {})
    for key in ["years_of_experience", "total_years_experience", "experience_years"]:
        if key in profile and profile[key] is not None:
            try:
                return float(profile[key])
            except ValueError:
                pass
                
    # 2. Fallback: Calculate from the 'career_history' array dates
    total_days = 0
    exp_list = candidate.get("career_history", candidate.get("experience", []))
    for exp in exp_list:
        start = exp.get("start_date", "")
        end = exp.get("end_date", "present")
        
        if start:
            try:
                # Handle YYYY-MM or YYYY-MM-DD formats
                start_str = start[:7] if len(start) >= 7 else start
                start_dt = datetime.strptime(start_str, "%Y-%m")
                
                if end == "present" or end == "" or end is None:
                    end_dt = datetime.now()
                else:
                    end_str = end[:7] if len(end) >= 7 else end
                    end_dt = datetime.strptime(end_str, "%Y-%m")
                    
                total_days += (end_dt - start_dt).days
            except Exception:
                continue
                
    return total_days / 365.25 if total_days > 0 else 0.0


def extract_features(candidate):
    cid = candidate.get("candidate_id", "")
    profile = candidate.get("profile", {})
    title = profile.get("current_title", profile.get("headline", ""))
    
    # Get robust experience calculation
    total_exp = get_total_experience(candidate)
    
    # Skills extraction (skills are at the root level)
    skills_raw = candidate.get("skills", [])
    skills = [s.get("name", "").lower() for s in skills_raw]
    
    # Honeypot & Quality Checks
    is_honeypot = False
    honeypot_reasons = []
    
    expert_skills = 0
    zero_month_experts = 0
    for s in skills_raw:
        if s.get("proficiency", "").lower() == "expert":
            expert_skills += 1
            # JSON uses 'duration_months' instead of 'years_experience'
            if s.get("duration_months", 0) == 0:
                zero_month_experts += 1
                
    if expert_skills >= 5 and zero_month_experts >= 3:
        is_honeypot = True
        honeypot_reasons.append("Claims expert proficiency in multiple skills with 0 months experience")

    # Check for company tenure impossibilities 
    for exp in candidate.get("career_history", []):
        start = exp.get("start_date", "")
        end = exp.get("end_date", "present")
        if start and end != "present":
            try:
                start_dt = datetime.strptime(start[:10], "%Y-%m-%d")
                end_dt = datetime.strptime(end[:10], "%Y-%m-%d")
                if (end_dt - start_dt).days < 0:
                    is_honeypot = True
                    honeypot_reasons.append("End date before start date")
            except:
                pass

    # Check for pure consulting background
    blacklisted = ["tcs", "infosys", "wipro", "accenture", "cognizant", "capgemini"]
    companies = [c.get("company", "").lower() for c in candidate.get("career_history", [])]
    has_blacklisted_company_only = False
    if companies and all(any(b in comp for b in blacklisted) for comp in companies):
        has_blacklisted_company_only = True

    # Behavioral signals (redrob_signals is at the root level)
    signals = candidate.get("redrob_signals", {})
    last_active_str = signals.get("last_active_date", "")
    is_active = False
    if last_active_str:
        try:
            last_active = datetime.strptime(last_active_str[:10], "%Y-%m-%d")
            if (datetime.now() - last_active).days <= 90:
                is_active = True
        except:
            pass
            
    response_rate = signals.get("recruiter_response_rate", 0.0)
    notice_period = signals.get("notice_period_days", 90)
    
    # Text for embedding
    text_for_embedding = f"{title}. {total_exp:.1f} years experience. Skills: {', '.join(skills)}."
    
    return {
        "candidate_id": cid,
        "current_title": title,
        "total_years_experience": round(total_exp, 1),
        "skills": skills,
        "text_for_embedding": text_for_embedding,
        "is_honeypot": is_honeypot,
        "honeypot_reasons": honeypot_reasons,
        "has_blacklisted_company_only": has_blacklisted_company_only,
        "is_active": is_active,
        "recruiter_response_rate": response_rate,
        "notice_period_days": notice_period
    }