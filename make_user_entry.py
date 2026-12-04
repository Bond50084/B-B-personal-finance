"""Erzeugt einen Eintrag für die Cloud-Run-Variable APP_USERS.

Aufruf:  python3 make_user_entry.py
Fragt E-Mail und Passwort ab (Passwort wird nicht angezeigt) und gibt eine Zeile aus,
die in Cloud Run unter "Variablen und Secrets" als Wert von APP_USERS eingetragen wird.
Mehrere Konten: Einträge mit ';' verbinden.
Zusätzlich wird der Eintrag an instance/app_users.txt angehängt (gitignored), damit er per gcloud
gesetzt werden kann:  gcloud run services update … --update-env-vars "^##^APP_USERS=$(paste -sd';' instance/app_users.txt)"
"""
import os
from getpass import getpass

from flask_bcrypt import generate_password_hash

email = input("E-Mail: ").strip().lower()
password = getpass("Passwort (wird nicht angezeigt): ")
if getpass("Passwort wiederholen: ") != password:
    raise SystemExit("Die Passwörter stimmen nicht überein.")
if len(password) < 10:
    raise SystemExit("Bitte mindestens 10 Zeichen verwenden.")
admin = input("Admin-Rechte? (j/N): ").strip().lower() == "j"

entry = f"{email}|{generate_password_hash(password).decode()}" + ("|admin" if admin else "")
os.makedirs("instance", exist_ok=True)
with open(os.path.join("instance", "app_users.txt"), "a") as f:
    f.write(entry + "\n")
print(f"\nKonto {email} gespeichert in instance/app_users.txt" + (" (Admin)" if admin else ""))
