"""
═══════════════════════════════════════════════════════════════════════════════
🛡️ MALICIOUS PACKAGE DETECTOR - Interactive Prediction Tool
═══════════════════════════════════════════════════════════════════════════════

This tool predicts whether an external package is malicious or not.
Uses the trained Random Forest model with explainable AI.

Usage: python3 predict_package.py
═══════════════════════════════════════════════════════════════════════════════
"""

import pickle
import numpy as np

# Load trained model
print("🔄 Loading trained model...")
try:
    with open('malicious_package_detector.pkl', 'rb') as f:
        model_data = pickle.load(f)
    model = model_data['model']
    scaler = model_data['scaler']
    feature_cols = model_data['feature_columns']
    explanations = model_data['feature_explanations']
    metrics = model_data['metrics']
    print("✅ Model loaded successfully!\n")
except FileNotFoundError:
    print("❌ Model not found! Run train_model.py first.")
    exit(1)

def get_input(prompt, default, input_type='int'):
    """Get user input with default value"""
    try:
        val = input(f"   {prompt} [{default}]: ").strip()
        if val == "":
            return default
        if input_type == 'int':
            return max(0, int(val))
        elif input_type == 'float':
            return max(0.0, min(1.0, float(val)))
        elif input_type == 'bool':
            return 1 if val.lower() in ['1', 'yes', 'y', 'true'] else 0
    except:
        return default

def predict_package(features):
    """Make prediction with explanations"""
    feature_vector = [features.get(col, 0) for col in feature_cols]
    feature_scaled = scaler.transform([feature_vector])[0]
    
    prediction = model.predict([feature_scaled])[0]
    probability = model.predict_proba([feature_scaled])[0]
    
    # Get contributing features for explanation
    importances = model.feature_importances_
    contributions = []
    for name, value, imp in zip(feature_cols, feature_vector, importances):
        if value > 0:
            contributions.append({
                'feature': name,
                'value': value,
                'contribution': value * imp,
                'explanation': explanations.get(name, name)
            })
    
    contributions = sorted(contributions, key=lambda x: x['contribution'], reverse=True)
    
    return {
        'is_malicious': bool(prediction),
        'confidence': probability[1] if prediction else probability[0],
        'malicious_prob': probability[1],
        'top_reasons': contributions[:5]
    }

def show_result(result, pkg_name):
    """Display prediction result"""
    status = "🚨 MALICIOUS" if result['is_malicious'] else "✅ SAFE"
    risk = "CRITICAL" if result['malicious_prob'] > 0.8 else "HIGH" if result['malicious_prob'] > 0.5 else "MEDIUM" if result['malicious_prob'] > 0.3 else "LOW"
    
    conf_str = f"{result['confidence']:.1%}"
    mal_str = f"{result['malicious_prob']:.1%}"
    
    print(f"""
╔══════════════════════════════════════════════════════════════════════╗
║  📦 Package: {pkg_name:<55}║
╠══════════════════════════════════════════════════════════════════════╣
║  Status:      {status:<53}║
║  Confidence:  {conf_str:<53}║
║  Risk Level:  {risk:<53}║
║  Malicious%:  {mal_str:<53}║
╚══════════════════════════════════════════════════════════════════════╝
""")
    
    if result['is_malicious']:
        print("🔍 WHY IS THIS PACKAGE MALICIOUS?")
        print("─" * 60)
        for i, reason in enumerate(result['top_reasons'], 1):
            print(f"   {i}. {reason['explanation']}")
            print(f"      ({reason['feature']} = {reason['value']})")
    else:
        print("✅ This package appears SAFE based on analyzed features.")
    
    # Risk bar
    bar_len = int(result['malicious_prob'] * 40)
    bar = "█" * bar_len + "░" * (40 - bar_len)
    print(f"\n   Safe [{bar}] Malicious")

def input_package_features():
    """Get package features from user"""
    print("\n" + "═" * 60)
    print("📝 ENTER PACKAGE FEATURES")
    print("═" * 60)
    print("(Press Enter to use default values)\n")
    
    pkg_name = input("   📦 Package name: ").strip() or "unknown-package"
    
    print("\n   --- Basic Info ---")
    features = {
        'downloads_count': get_input("Downloads count", 1000, 'int'),
        'age_days': get_input("Package age (days)", 30, 'int'),
        'maintainer_changes': get_input("Maintainer changes (0-5)", 0, 'int'),
        'dependency_count': get_input("Number of dependencies", 5, 'int'),
        'new_dependencies': get_input("New dependencies added", 0, 'int'),
    }
    
    print("\n   --- Code Changes ---")
    features.update({
        'code_lines_added': get_input("Lines of code added", 50, 'int'),
        'code_lines_removed': get_input("Lines of code removed", 10, 'int'),
        'code_change_ratio': get_input("Code change ratio (0.0-1.0)", 0.1, 'float'),
    })
    
    print("\n   --- Install Hooks ---")
    features.update({
        'has_install_scripts': get_input("Has install scripts? (0/1)", 0, 'bool'),
        'has_postinstall_hook': get_input("Has postinstall hook? (0/1)", 0, 'bool'),
    })
    
    print("\n   --- Network Activity ---")
    features.update({
        'network_calls_count': get_input("Network call count", 0, 'int'),
        'external_urls_count': get_input("External URL count", 0, 'int'),
        'suspicious_urls': get_input("Suspicious URL count", 0, 'int'),
    })
    
    print("\n   --- File System Access ---")
    features.update({
        'file_system_read_ops': get_input("File read operations", 2, 'int'),
        'file_system_write_ops': get_input("File write operations", 1, 'int'),
        'env_var_access': get_input("Accesses env vars? (0/1)", 0, 'bool'),
    })
    
    print("\n   --- Code Obfuscation ---")
    features.update({
        'obfuscation_score': get_input("Obfuscation score (0.0-1.0)", 0.1, 'float'),
        'minified_code': get_input("Code is minified? (0/1)", 0, 'bool'),
        'eval_usage': get_input("eval() usage count", 0, 'int'),
        'exec_usage': get_input("exec() usage count", 0, 'int'),
        'base64_encoding': get_input("Base64 string count", 0, 'int'),
        'crypto_operations': get_input("Crypto operations? (0/1)", 0, 'bool'),
    })
    
    print("\n   --- Malicious Patterns ---")
    features.update({
        'shell_command_exec': get_input("Executes shell commands? (0/1)", 0, 'bool'),
        'remote_code_download': get_input("Downloads remote code? (0/1)", 0, 'bool'),
        'data_exfiltration_patterns': get_input("Data exfiltration? (0/1)", 0, 'bool'),
        'keylogger_patterns': get_input("Keylogger patterns? (0/1)", 0, 'bool'),
        'backdoor_patterns': get_input("Backdoor patterns? (0/1)", 0, 'bool'),
    })
    
    print("\n   --- Identity Checks ---")
    features.update({
        'typosquatting_score': get_input("Typosquatting score (0.0-1.0)", 0.05, 'float'),
        'name_similarity_popular': get_input("Name similarity to popular (0.0-1.0)", 0.1, 'float'),
        'author_email_disposable': get_input("Disposable email? (0/1)", 0, 'bool'),
        'author_new_account': get_input("New author account? (0/1)", 0, 'bool'),
    })
    
    print("\n   --- Quality Indicators ---")
    features.update({
        'has_readme': get_input("Has README? (0/1)", 1, 'bool'),
        'has_license': get_input("Has LICENSE? (0/1)", 1, 'bool'),
        'has_tests': get_input("Has tests? (0/1)", 1, 'bool'),
        'version_jump_suspicious': get_input("Suspicious version jump? (0/1)", 0, 'bool'),
        'release_time_anomaly': get_input("Release time anomaly? (0/1)", 0, 'bool'),
    })
    
    return pkg_name, features

# ═══════════════════════════════════════════════════════════════════════════════
# PRESET TEST CASES
# ═══════════════════════════════════════════════════════════════════════════════

PRESETS = {
    '1': ('Safe Package (e.g., requests)', {
        'downloads_count': 500000, 'age_days': 1500, 'maintainer_changes': 1,
        'dependency_count': 8, 'new_dependencies': 0, 'code_lines_added': 50,
        'code_lines_removed': 20, 'code_change_ratio': 0.05, 'has_install_scripts': 0,
        'has_postinstall_hook': 0, 'network_calls_count': 1, 'external_urls_count': 1,
        'suspicious_urls': 0, 'file_system_read_ops': 5, 'file_system_write_ops': 2,
        'env_var_access': 0, 'crypto_operations': 0, 'obfuscation_score': 0.05,
        'minified_code': 0, 'eval_usage': 0, 'exec_usage': 0, 'base64_encoding': 0,
        'shell_command_exec': 0, 'remote_code_download': 0, 'data_exfiltration_patterns': 0,
        'keylogger_patterns': 0, 'backdoor_patterns': 0, 'typosquatting_score': 0.02,
        'name_similarity_popular': 0.05, 'author_email_disposable': 0, 'author_new_account': 0,
        'has_readme': 1, 'has_license': 1, 'has_tests': 1, 'version_jump_suspicious': 0,
        'release_time_anomaly': 0
    }),
    '2': ('Typosquatting Attack (reqeusts)', {
        'downloads_count': 45, 'age_days': 3, 'maintainer_changes': 1,
        'dependency_count': 2, 'new_dependencies': 2, 'code_lines_added': 350,
        'code_lines_removed': 0, 'code_change_ratio': 0.95, 'has_install_scripts': 1,
        'has_postinstall_hook': 1, 'network_calls_count': 12, 'external_urls_count': 8,
        'suspicious_urls': 6, 'file_system_read_ops': 25, 'file_system_write_ops': 20,
        'env_var_access': 1, 'crypto_operations': 1, 'obfuscation_score': 0.88,
        'minified_code': 1, 'eval_usage': 4, 'exec_usage': 3, 'base64_encoding': 10,
        'shell_command_exec': 1, 'remote_code_download': 1, 'data_exfiltration_patterns': 1,
        'keylogger_patterns': 0, 'backdoor_patterns': 0, 'typosquatting_score': 0.95,
        'name_similarity_popular': 0.98, 'author_email_disposable': 1, 'author_new_account': 1,
        'has_readme': 0, 'has_license': 0, 'has_tests': 0, 'version_jump_suspicious': 1,
        'release_time_anomaly': 1
    }),
    '3': ('Data Stealer Package', {
        'downloads_count': 25, 'age_days': 2, 'maintainer_changes': 1,
        'dependency_count': 1, 'new_dependencies': 1, 'code_lines_added': 500,
        'code_lines_removed': 0, 'code_change_ratio': 1.0, 'has_install_scripts': 1,
        'has_postinstall_hook': 1, 'network_calls_count': 18, 'external_urls_count': 12,
        'suspicious_urls': 10, 'file_system_read_ops': 45, 'file_system_write_ops': 8,
        'env_var_access': 1, 'crypto_operations': 1, 'obfuscation_score': 0.92,
        'minified_code': 1, 'eval_usage': 6, 'exec_usage': 4, 'base64_encoding': 15,
        'shell_command_exec': 1, 'remote_code_download': 1, 'data_exfiltration_patterns': 1,
        'keylogger_patterns': 1, 'backdoor_patterns': 0, 'typosquatting_score': 0.35,
        'name_similarity_popular': 0.4, 'author_email_disposable': 1, 'author_new_account': 1,
        'has_readme': 0, 'has_license': 0, 'has_tests': 0, 'version_jump_suspicious': 1,
        'release_time_anomaly': 1
    }),
    '4': ('Backdoor/RAT Package', {
        'downloads_count': 15, 'age_days': 1, 'maintainer_changes': 1,
        'dependency_count': 3, 'new_dependencies': 3, 'code_lines_added': 800,
        'code_lines_removed': 0, 'code_change_ratio': 1.0, 'has_install_scripts': 1,
        'has_postinstall_hook': 1, 'network_calls_count': 22, 'external_urls_count': 15,
        'suspicious_urls': 12, 'file_system_read_ops': 50, 'file_system_write_ops': 40,
        'env_var_access': 1, 'crypto_operations': 1, 'obfuscation_score': 0.96,
        'minified_code': 1, 'eval_usage': 8, 'exec_usage': 7, 'base64_encoding': 20,
        'shell_command_exec': 1, 'remote_code_download': 1, 'data_exfiltration_patterns': 1,
        'keylogger_patterns': 0, 'backdoor_patterns': 1, 'typosquatting_score': 0.25,
        'name_similarity_popular': 0.3, 'author_email_disposable': 1, 'author_new_account': 1,
        'has_readme': 0, 'has_license': 0, 'has_tests': 0, 'version_jump_suspicious': 1,
        'release_time_anomaly': 1
    }),
}

def use_preset():
    """Use a preset scenario"""
    print("\n" + "═" * 60)
    print("📋 PRESET SCENARIOS")
    print("═" * 60)
    for key, (name, _) in PRESETS.items():
        print(f"   {key}. {name}")
    print()
    
    choice = input("   Select preset (1-4): ").strip()
    if choice in PRESETS:
        return PRESETS[choice]
    return PRESETS['1']

# ═══════════════════════════════════════════════════════════════════════════════
# MAIN MENU
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    print("═" * 60)
    print("🛡️  MALICIOUS PACKAGE DETECTOR")
    print("═" * 60)
    print(f"Model Accuracy: {metrics['accuracy']:.1%} | F1: {metrics['f1_score']:.1%}")
    
    while True:
        print("\n📋 OPTIONS:")
        print("   1. 🔍 Analyze package (enter features)")
        print("   2. 📋 Use preset scenario")
        print("   3. 📊 Show model metrics")
        print("   4. ❌ Exit")
        
        choice = input("\n   Select (1-4): ").strip()
        
        if choice == '1':
            pkg_name, features = input_package_features()
            result = predict_package(features)
            show_result(result, pkg_name)
            
        elif choice == '2':
            pkg_name, features = use_preset()
            result = predict_package(features)
            show_result(result, pkg_name)
            
        elif choice == '3':
            print(f"""
┌──────────────────────────────────────┐
│      📊 MODEL METRICS                │
├──────────────────────────────────────┤
│  Accuracy:  {metrics['accuracy']:.2%}               │
│  Precision: {metrics['precision']:.2%}               │
│  Recall:    {metrics['recall']:.2%}               │
│  F1-Score:  {metrics['f1_score']:.2%}               │
│  ROC-AUC:   {metrics['roc_auc']:.2%}               │
└──────────────────────────────────────┘
""")
            
        elif choice == '4':
            print("\n👋 Goodbye! Stay safe from supply chain attacks!\n")
            break
        
        input("\n   Press Enter to continue...")

if __name__ == "__main__":
    main()
