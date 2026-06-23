def score_candidate(feat, role_profile, sem_score, cfg):
    weights = cfg["scoring_weights"]
    
    # 1. Skills match
    must_haves = role_profile["must_have_skills"]
    matched = [s for s in must_haves if s in feat["skills"]]
    skills_score = len(matched) / len(must_haves) if must_haves else 0
    
    # 2. Experience match
    exp = feat["total_years_experience"]
    min_y = role_profile["min_years"]
    max_y = role_profile["max_years"]
    if min_y <= exp <= max_y + 2:
        exp_score = 1.0
    elif exp < min_y:
        exp_score = exp / min_y
    else:
        exp_score = max(0, 1.0 - (exp - max_y) / 10.0)
        
    # 3. Behavioral signals
    beh_score = 0.4  # Base
    if feat["is_active"]:
        beh_score += 0.2
    if feat["recruiter_response_rate"] > 0.5:
        beh_score += 0.2
    if feat["notice_period_days"] <= 30:
        beh_score += 0.2
    beh_score = min(1.0, beh_score)
    
    # Calculate weighted score
    final_score = (
        sem_score * weights["semantic"] +
        skills_score * weights["skills_match"] +
        exp_score * weights["experience_match"] +
        beh_score * weights["behavioral_signals"]
    )
    
    # Apply Penalties (Disqualifiers)
    penalty = 1.0
    if feat["is_honeypot"]:
        penalty = 0.0  # Instant kill
    if feat["has_blacklisted_company_only"]:
        penalty *= 0.5  # Downweight pure consulting
        
    final_score *= penalty
    
    breakdown = {
        "sem_score": sem_score,
        "skills_score": skills_score,
        "matched_skills": matched,
        "exp_score": exp_score,
        "beh_score": beh_score,
        "penalty": penalty,
        "concerns": []
    }
    
    if feat["is_honeypot"]:
        breakdown["concerns"].append("Honeypot/Impossible profile detected")
    if feat["has_blacklisted_company_only"]:
        breakdown["concerns"].append("Pure consulting background")
    if not feat["is_active"]:
        breakdown["concerns"].append("Inactive on platform")
    if feat["recruiter_response_rate"] < 0.3:
        breakdown["concerns"].append("Low response rate")
        
    return final_score, breakdown