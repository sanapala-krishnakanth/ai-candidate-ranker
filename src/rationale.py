def generate_rationale(feat, breakdown, role_profile):
    parts = []
    
    # Intro
    parts.append(f"{feat['current_title']} with {feat['total_years_experience']} yrs exp")
    
    # Skills
    if breakdown["matched_skills"]:
        parts.append(f"Strong match for {', '.join(breakdown['matched_skills'][:3])}")
    else:
        missing = [s for s in role_profile["must_have_skills"] if s not in feat["skills"]]
        parts.append(f"Missing key skills: {', '.join(missing[:2])}")
        
    # Concerns
    if breakdown["concerns"]:
        parts.append(f"Concerns: {'; '.join(breakdown['concerns'])}")
    else:
        parts.append("Strong behavioral signals")
        
    return "; ".join(parts) + "."