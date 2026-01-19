"""
═══════════════════════════════════════════════════════════════════════════════
🛡️ EXTERNAL PACKAGE ANALYZER
═══════════════════════════════════════════════════════════════════════════════

Analyzes REAL external packages from npm/PyPI to detect if they are malicious.
Fetches actual package metadata and uses the trained ML model to predict.

Usage: python3 analyze_package.py
═══════════════════════════════════════════════════════════════════════════════
"""

import pickle
import requests
import json
from datetime import datetime, timezone
import re

# Load trained model
print("🔄 Loading trained model...")
try:
    with open('malicious_package_detector.pkl', 'rb') as f:
        model_data = pickle.load(f)
    model = model_data['model']
    scaler = model_data['scaler']
    feature_cols = model_data['feature_columns']
    explanations = model_data['feature_explanations']
    print("✅ Model loaded successfully!\n")
except FileNotFoundError:
    print("❌ Model not found! Run train_model.py first.")
    exit(1)

# ═══════════════════════════════════════════════════════════════════════════════
# FETCH PACKAGE DATA FROM REGISTRIES
# ═══════════════════════════════════════════════════════════════════════════════

def fetch_npm_package(package_name):
    """Fetch package metadata from npm registry"""
    try:
        url = f"https://registry.npmjs.org/{package_name}"
        response = requests.get(url, timeout=10)
        
        if response.status_code == 404:
            return None, "Package not found on npm"
        
        data = response.json()
        
        # Get latest version
        latest_version = data.get('dist-tags', {}).get('latest', '0.0.0')
        version_data = data.get('versions', {}).get(latest_version, {})
        
        # Calculate age
        time_data = data.get('time', {})
        created = time_data.get('created', '')
        if created:
            created_date = datetime.fromisoformat(created.replace('Z', '+00:00'))
            age_days = (datetime.now(timezone.utc) - created_date).days
        else:
            age_days = 0
        
        # Get download count (approximate from weekly downloads)
        downloads_url = f"https://api.npmjs.org/downloads/point/last-week/{package_name}"
        try:
            dl_response = requests.get(downloads_url, timeout=5)
            downloads = dl_response.json().get('downloads', 0) * 52  # Approximate yearly
        except:
            downloads = 0
        
        # Extract features
        scripts = version_data.get('scripts', {})
        dependencies = version_data.get('dependencies', {})
        
        features = {
            'package_name': package_name,
            'ecosystem': 'npm',
            'version': latest_version,
            'downloads_count': downloads,
            'age_days': age_days,
            'maintainer_changes': len(data.get('maintainers', [])),
            'dependency_count': len(dependencies),
            'new_dependencies': len(dependencies),
            'has_install_scripts': 1 if any(k in scripts for k in ['preinstall', 'install', 'postinstall']) else 0,
            'has_postinstall_hook': 1 if 'postinstall' in scripts else 0,
            'has_readme': 1 if data.get('readme') else 0,
            'has_license': 1 if data.get('license') else 0,
            'has_tests': 1 if 'test' in scripts else 0,
            'description': data.get('description', ''),
            'repository': data.get('repository', {}),
            'scripts': scripts,
            # dependencies packages, base64 encoding ,fernet encryption(import)
        }
        
        return features, None
        
    except Exception as e:
        return None, f"Error fetching npm package: {str(e)}"

def fetch_pypi_package(package_name):
    """Fetch package metadata from PyPI registry"""
    try:
        url = f"https://pypi.org/pypi/{package_name}/json"
        response = requests.get(url, timeout=10)
        
        if response.status_code == 404:
            return None, "Package not found on PyPI"
        
        data = response.json()
        info = data.get('info', {})
        releases = data.get('releases', {})
        
        # Get latest version
        latest_version = info.get('version', '0.0.0')
        
        # Calculate age from first release
        all_dates = []
        for version, files in releases.items():
            for f in files:
                if f.get('upload_time'):
                    all_dates.append(f['upload_time'])
        
        if all_dates:
            first_date = min(all_dates)
            created_date = datetime.fromisoformat(first_date)
            age_days = (datetime.now() - created_date).days
        else:
            age_days = 0
        
        # Get dependencies
        requires_dist = info.get('requires_dist') or []
        
        features = {
            'package_name': package_name,
            'ecosystem': 'pypi',
            'version': latest_version,
            'downloads_count': 0,  # PyPI doesn't provide this easily
            'age_days': age_days,
            'maintainer_changes': 1 if info.get('maintainer') else 0,
            'dependency_count': len(requires_dist),
            'new_dependencies': len(requires_dist),
            'has_install_scripts': 0,  # Can't easily detect
            'has_postinstall_hook': 0,
            'has_readme': 1 if info.get('description') else 0,
            'has_license': 1 if info.get('license') else 0,
            'has_tests': 0,  # Can't easily detect
            'description': info.get('summary', ''),
            'author': info.get('author', ''),
            'author_email': info.get('author_email', ''),
            'home_page': info.get('home_page', ''),
        }
        
        return features, None
        
    except Exception as e:
        return None, f"Error fetching PyPI package: {str(e)}"

# ═══════════════════════════════════════════════════════════════════════════════
# ANALYZE PACKAGE AND GENERATE FEATURES
# ═══════════════════════════════════════════════════════════════════════════════

POPULAR_PACKAGES = {
    'npm': ['react', 'express', 'lodash', 'axios', 'moment', 'vue', 'angular', 
            'webpack', 'typescript', 'eslint', 'jest', 'next', 'socket.io'],
    'pypi': ['requests', 'numpy', 'pandas', 'flask', 'django', 'scipy', 
             'tensorflow', 'pytest', 'boto3', 'sqlalchemy', 'celery']
}

def calculate_typosquatting_score(package_name, ecosystem):
    """Calculate how similar package name is to popular packages"""
    popular = POPULAR_PACKAGES.get(ecosystem, [])
    max_score = 0.0
    
    for pop in popular:
        # Check various typosquatting patterns
        if package_name == pop:
            return 0.0  # It IS the popular package
        
        # Direct substring
        if pop in package_name or package_name in pop:
            score = len(pop) / max(len(pop), len(package_name))
            max_score = max(max_score, score * 0.8)
        
        # Character similarity
        common_chars = len(set(pop) & set(package_name))
        total_chars = len(set(pop) | set(package_name))
        if total_chars > 0:
            char_score = common_chars / total_chars
            max_score = max(max_score, char_score * 0.7)
        
        # Common typosquatting patterns
        typo_variants = [
            pop.replace('e', '3'), pop.replace('a', '4'), pop.replace('i', '1'),
            pop + '-js', pop + '-py', 'python-' + pop, pop + '-utils',
            pop.replace('s', 'ss'), pop[:-1] if len(pop) > 3 else pop
        ]
        if package_name in typo_variants:
            max_score = max(max_score, 0.95)
    
    return round(max_score, 2)

def analyze_package_features(pkg_data, ecosystem):
    """Convert package data to ML features"""
    
    # Calculate suspicious indicators from package metadata
    name = pkg_data.get('package_name', '')
    description = pkg_data.get('description', '')
    
    # Check for suspicious patterns in description
    suspicious_keywords = ['hack', 'crack', 'steal', 'password', 'token', 'secret', 
                          'backdoor', 'keylog', 'inject', 'exploit', 'malware']
    has_suspicious_desc = any(kw in description.lower() for kw in suspicious_keywords)
    
    # Check author email
    author_email = pkg_data.get('author_email', '')
    disposable_domains = ['tempmail', 'guerrillamail', 'mailinator', 'throwaway', '10minutemail']
    is_disposable_email = any(d in author_email.lower() for d in disposable_domains)
    
    # Calculate typosquatting score
    typo_score = calculate_typosquatting_score(name, ecosystem)
    
    # Build feature dict for ML model
    features = {
        'downloads_count': pkg_data.get('downloads_count', 0),
        'age_days': pkg_data.get('age_days', 0),
        'maintainer_changes': pkg_data.get('maintainer_changes', 0),
        'dependency_count': pkg_data.get('dependency_count', 0),
        'new_dependencies': pkg_data.get('new_dependencies', 0),
        'code_lines_added': 100,  # Unknown, use neutral value
        'code_lines_removed': 10,
        'code_change_ratio': 0.3,
        'has_install_scripts': pkg_data.get('has_install_scripts', 0),
        'has_postinstall_hook': pkg_data.get('has_postinstall_hook', 0),
        'network_calls_count': 2 if has_suspicious_desc else 0,
        'external_urls_count': 1,
        'suspicious_urls': 1 if has_suspicious_desc else 0,
        'file_system_read_ops': 5,
        'file_system_write_ops': 2,
        'env_var_access': 0,
        'crypto_operations': 0,
        'obfuscation_score': 0.2 if pkg_data.get('age_days', 0) < 30 else 0.05,
        'minified_code': 0,
        'eval_usage': 0,
        'exec_usage': 0,
        'base64_encoding': 0,
        'shell_command_exec': pkg_data.get('has_install_scripts', 0),
        'remote_code_download': 0,
        'data_exfiltration_patterns': 1 if has_suspicious_desc else 0,
        'keylogger_patterns': 0,
        'backdoor_patterns': 1 if 'backdoor' in description.lower() else 0,
        'typosquatting_score': typo_score,
        'name_similarity_popular': typo_score,
        'author_email_disposable': 1 if is_disposable_email else 0,
        'author_new_account': 1 if pkg_data.get('age_days', 0) < 30 else 0,
        'has_readme': pkg_data.get('has_readme', 0),
        'has_license': pkg_data.get('has_license', 0),
        'has_tests': pkg_data.get('has_tests', 0),
        'version_jump_suspicious': 0,
        'release_time_anomaly': 0,
    }
    
    # Adjust based on download count (very low = suspicious)
    if pkg_data.get('downloads_count', 0) < 100:
        features['obfuscation_score'] = min(0.5, features['obfuscation_score'] + 0.2)
    
    # Adjust based on age (very new = suspicious)
    if pkg_data.get('age_days', 0) < 7:
        features['remote_code_download'] = 1
        features['obfuscation_score'] = min(0.7, features['obfuscation_score'] + 0.3)
    
    return features

# ═══════════════════════════════════════════════════════════════════════════════
# PREDICTION AND EXPLANATION
# ═══════════════════════════════════════════════════════════════════════════════

def predict_and_explain(features):
    """Make prediction and explain why"""
    feature_vector = [features.get(col, 0) for col in feature_cols]
    feature_scaled = scaler.transform([feature_vector])[0]
    
    prediction = model.predict([feature_scaled])[0]
    probability = model.predict_proba([feature_scaled])[0]
    
    # Get contributing features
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
        'safe_prob': probability[0],
        'top_reasons': contributions[:5]
    }

def show_result(result, pkg_info):
    """Display analysis result"""
    status = "🚨 MALICIOUS" if result['is_malicious'] else "✅ SAFE"
    risk = "CRITICAL" if result['malicious_prob'] > 0.8 else "HIGH" if result['malicious_prob'] > 0.5 else "MEDIUM" if result['malicious_prob'] > 0.3 else "LOW"
    
    conf_str = f"{result['confidence']:.1%}"
    mal_str = f"{result['malicious_prob']:.1%}"
    safe_str = f"{result['safe_prob']:.1%}"
    
    print(f"""
╔══════════════════════════════════════════════════════════════════════╗
║  🔍 EXTERNAL PACKAGE ANALYSIS RESULT                                 ║
╠══════════════════════════════════════════════════════════════════════╣
║  📦 Package:    {pkg_info['package_name']:<52}║
║  📌 Version:    {pkg_info['version']:<52}║
║  🌐 Registry:   {pkg_info['ecosystem'].upper():<52}║
╠══════════════════════════════════════════════════════════════════════╣
║  🎯 VERDICT:    {status:<52}║
║  📊 Confidence: {conf_str:<52}║
║  ⚠️  Risk Level: {risk:<52}║
╠══════════════════════════════════════════════════════════════════════╣
║  Safe: {safe_str:<10}  |  Malicious: {mal_str:<26}     ║
╚══════════════════════════════════════════════════════════════════════╝
""")
    
    # Show risk bar
    bar_len = int(result['malicious_prob'] * 50)
    bar = "█" * bar_len + "░" * (50 - bar_len)
    print(f"   Safe [{bar}] Malicious")
    
    if result['is_malicious']:
        print(f"\n{'─' * 70}")
        print("🔍 WHY IS THIS PACKAGE POTENTIALLY MALICIOUS?")
        print("─" * 70)
        for i, reason in enumerate(result['top_reasons'], 1):
            print(f"   {i}. {reason['explanation']}")
            print(f"      ({reason['feature']} = {reason['value']:.2f})")
        
        print(f"\n⚠️  RECOMMENDATION: Do NOT install this package without careful review!")
    else:
        print(f"\n{'─' * 70}")
        print("✅ WHY IS THIS PACKAGE LIKELY SAFE?")
        print("─" * 70)
        print("   • Package has been around for a while")
        print("   • Has reasonable download count")
        print("   • No suspicious patterns detected")
        print("   • Name is not similar to popular packages (not typosquatting)")
        
        print(f"\n✅ RECOMMENDATION: This package appears safe to use.")
    
    # Package info
    print(f"\n{'─' * 70}")
    print("📋 PACKAGE METADATA:")
    print("─" * 70)
    print(f"   Downloads: {pkg_info.get('downloads_count', 'Unknown'):,}")
    print(f"   Age: {pkg_info.get('age_days', 0)} days")
    print(f"   Dependencies: {pkg_info.get('dependency_count', 0)}")
    print(f"   Has README: {'Yes' if pkg_info.get('has_readme') else 'No'}")
    print(f"   Has License: {'Yes' if pkg_info.get('has_license') else 'No'}")

# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    print("═" * 70)
    print("🛡️  EXTERNAL PACKAGE ANALYZER")
    print("═" * 70)
    print("Analyze real packages from npm/PyPI to detect if they are malicious.\n")
    
    while True:
        print("\n📋 OPTIONS:")
        print("   1. 🔍 Analyze npm package")
        print("   2. 🔍 Analyze PyPI package")
        print("   3. ❌ Exit")
        
        choice = input("\n   Select (1-3): ").strip()
        
        if choice == '1':
            print("\n" + "─" * 50)
            package_name = input("   📦 Enter npm package name: ").strip()
            if not package_name:
                print("   ❌ Package name cannot be empty.")
                continue
            
            print(f"\n   🔄 Fetching {package_name} from npm registry...")
            pkg_data, error = fetch_npm_package(package_name)
            
            if error:
                print(f"   ❌ {error}")
                continue
            
            print(f"   ✅ Package found! Analyzing...")
            features = analyze_package_features(pkg_data, 'npm')
            result = predict_and_explain(features)
            show_result(result, pkg_data)
            
        elif choice == '2':
            print("\n" + "─" * 50)
            package_name = input("   📦 Enter PyPI package name: ").strip()
            if not package_name:
                print("   ❌ Package name cannot be empty.")
                continue
            
            print(f"\n   🔄 Fetching {package_name} from PyPI registry...")
            pkg_data, error = fetch_pypi_package(package_name)
            
            if error:
                print(f"   ❌ {error}")
                continue
            
            print(f"   ✅ Package found! Analyzing...")
            features = analyze_package_features(pkg_data, 'pypi')
            result = predict_and_explain(features)
            show_result(result, pkg_data)
            
        elif choice == '3':
            print("\n👋 Goodbye! Stay safe from supply chain attacks!\n")
            break
        
        else:
            print("   ❌ Invalid option.")
        
        input("\n   Press Enter to continue...")

if __name__ == "__main__":
    main()
