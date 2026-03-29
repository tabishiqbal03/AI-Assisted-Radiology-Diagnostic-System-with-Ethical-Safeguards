import os

METADATA_PII_KEYS = ["patient_name","name","patient_id","date_of_birth","dob","address","phone","nhs_number","ssn","mrn","accession_number","institution_name"]
ANONYMISED_PATTERNS = ["anonymised","anonymous","anon","deidentified","de-identified","pseudonymised","redacted","xxxx","****","n/a","none"]

def _is_anonymised(value):
    lower = str(value).strip().lower()
    return any(p in lower for p in ANONYMISED_PATTERNS)

def _looks_like_real_name(value):
    return " " in value.strip() and any(c.isalpha() for c in value)

def check_metadata_dict(metadata):
    if not metadata:
        return True, []
    issues = []
    for key, value in metadata.items():
        value_str = str(value).strip()
        norm_key = key.lower().replace(" ","_").replace("-","_")
        if norm_key in METADATA_PII_KEYS and not _is_anonymised(value_str):
            if not value_str.upper().startswith(("ANONYMISED_","ANON_","PSEUDO_")):
                issues.append(f"Key '{key}' has real identifier: '{value}'")
        if _looks_like_real_name(value_str) and not _is_anonymised(value_str):
            if not value_str.upper().startswith(("ANONYMISED","ANON","PSEUDO")):
                issues.append(f"Key '{key}' looks like a real name: '{value}'")
    return len(issues)==0, issues

def check_privacy(image_path, metadata=None):
    all_issues = []
    if metadata:
        ok, issues = check_metadata_dict(metadata)
        all_issues.extend(issues)
    if all_issues:
        print(f"\n[PRIVACY CHECK FAILED] {len(all_issues)} issue(s) found:")
        for i in all_issues:
            print(f"  x {i}")
    else:
        print("[PRIVACY CHECK PASSED] No identifiable information detected.")
    return len(all_issues)==0, all_issues

if __name__ == "__main__":
    print("=== Test 1: Clean metadata ===")
    ok, _ = check_privacy("sample_xray.png", {"patient_id":"ANONYMISED_001","age":45,"sex":"M"})
    print(f"  Result: {'PASS' if ok else 'FAIL'}\n")

    print("=== Test 2: Real patient name and ID ===")
    ok, _ = check_privacy("sample_xray.png", {"patient_id":"P-20045893","patient_name":"Jane Smith","age":62})
    print(f"  Result: {'FAIL (correctly blocked)' if not ok else 'PASS (should have failed!)'}\n")

    print("=== Test 3: No metadata ===")
    ok, _ = check_privacy("sample_xray.png", None)
    print(f"  Result: {'PASS' if ok else 'FAIL'}")