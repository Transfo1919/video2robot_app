# video2robot_app

Application web (Flask) qui orchestre la chaîne vidéo vers G1 : extraction de pose (PromptHMR), retargeting (GMR), puis entraînement de la politique (mjlab).

Lancement : `python app.py`, puis ouvrir le port 5000 depuis le même réseau. Les chemins des environnements sont en haut de `app.py`.

La procédure complète est dans le dépôt video2g1.
