"""
Script de diagnostic pour identifier les problèmes avec GPT-OSS
"""
import torch
import transformers
import accelerate
import os
import sys

print("=== DIAGNOSTIC GPT-OSS ===\n")

# Vérifier les versions
print("📋 Versions des dépendances:")
print(f"  • Python: {sys.version}")
print(f"  • PyTorch: {torch.__version__}")
print(f"  • Transformers: {transformers.__version__}")
print(f"  • Accelerate: {accelerate.__version__}")

# Vérifier CUDA
print(f"\n🖥️  GPU:")
print(f"  • CUDA disponible: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"  • Version CUDA: {torch.version.cuda}")
    print(f"  • Nombre de GPU: {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        memory_gb = props.total_memory / (1024**3)
        print(f"  • GPU {i}: {props.name} ({memory_gb:.1f} GB)")

# Vérifier l'espace disque
print(f"\n💾 Espace disque:")
cwd = os.getcwd()
total, used, free = os.statvfs(cwd) if hasattr(os, 'statvfs') else (0, 0, 0)
if total > 0:
    free_gb = (free * total) / (1024**3)
    print(f"  • Espace libre: {free_gb:.1f} GB")
else:
    print("  • Impossible de déterminer l'espace disque")

# Vérifier les dossiers
print(f"\n📁 Dossiers:")
folders = ["./offload", "./cache", "./.cache"]
for folder in folders:
    if os.path.exists(folder):
        size = sum(os.path.getsize(os.path.join(dirpath, filename))
                  for dirpath, dirnames, filenames in os.walk(folder)
                  for filename in filenames) / (1024**2)
        print(f"  • {folder}: existe ({size:.1f} MB)")
    else:
        print(f"  • {folder}: n'existe pas")

# Test de chargement tokenizer
print(f"\n🔤 Test tokenizer:")
try:
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("openai/gpt-oss-20b", trust_remote_code=True)
    print("  ✅ Tokenizer chargé avec succès")
    print(f"  • Vocab size: {tokenizer.vocab_size}")
except Exception as e:
    print(f"  ❌ Erreur tokenizer: {e}")

# Recommandations
print(f"\n💡 Recommandations:")
print("  1. Assurez-vous d'avoir au moins 15GB d'espace libre")
print("  2. Vérifiez que transformers >= 4.36.0")
print("  3. Supprimez les dossiers cache corrompus")
print("  4. Utilisez start_simple.py si start.py échoue")

print("\n=== FIN DIAGNOSTIC ===")