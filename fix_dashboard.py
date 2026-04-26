#!/usr/bin/env python3
import re

# Read the corrupted file
with open(r'c:\Users\User\OneDrive\Desktop\startup\startup\frontend\src\components\AnalyticsDashboard.js', 'r', encoding='utf-8') as f:
    content = f.read()

# Fix 1: Remove duplicate setTimeout blocks that appear after toBlob callback
# Look for the pattern where setTimeout appears right after toBlob without proper closing
pattern1 = r"(}, 'image/jpeg');)\s*(// Fallback timer.*?setTimeout\(\(\) => \{[\s\S]*?\}, SCAN_RESTART_DELAY_MS\);)"
replacement1 = r"\1"
content = re.sub(pattern1, replacement1, content, flags=re.DOTALL)

# Fix 2: Add missing catch block after the try for log_failed_scan in else branch
# Find the pattern where try { await fetch(...log_failed_scan...); } is missing catch
pattern2 = r"(try \{\s*await fetch\('http://localhost:8000/log_failed_scan'.*?\}\);)(\s*// Quick restart)"
def add_catch(match):
    return match.group(1) + '''\n        } catch (logError) {\n          console.error('Failed to log mismatch:', logError);\n        }\n        \n        // Show mismatch card\n        addToResultQueue({\n          full_name: rfidData.user?.full_name || 'MISMATCH',\n          id_no: rfidData.user?.id_no || 'Unknown',\n          department: rfidData.user?.department || 'FACE MISMATCH',\n          status: 'MISMATCH',\n          failure_reason: `Face mismatch - Scanned ID: ${rfidData.user?.id_no}`,\n          image_path: rfidData.user?.image_path || '/static/images/urioslogo.jpg',\n          log_time: new Date().toLocaleTimeString([], {hour: '2-digit', minute:'2-digit'})\n        });''' + match.group(2)

content = re.sub(pattern2, add_catch, content, flags=re.DOTALL)

# Write fixed content
with open(r'c:\Users\User\OneDrive\Desktop\startup\startup\frontend\src\components\AnalyticsDashboard.js', 'w', encoding='utf-8') as f:
    f.write(content)

print("Fixed AnalyticsDashboard.js")
