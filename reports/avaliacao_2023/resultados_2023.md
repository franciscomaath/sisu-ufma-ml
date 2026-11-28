# Resultados no teste (2023)

Gerado por `python -m src.avaliacao --etapa avaliar`.
Inscrições com alvo: 91178; positivas: 7076; sem corte de 2022: 7523.

A regra não tem Brier: seu escore (nota − corte anterior) não é probabilidade. Os modelos sem
recalibração usam o limiar padrão 0.5; o modelo final, 0.3086053412462908.

| abordagem | limiar | ap | roc_auc | brier | precisao | revocacao | f1 | vp | fp | fn | vn | media_prevista | taxa_observada |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Regra histórica (>=) | – | 0.7847 | 0.8872 | – | 0.7536 | 0.7787 | 0.7659 | 5510 | 1802 | 1566 | 82300 | – | 0.0776 |
| Logística sem recalibração | 0.5000 | 0.8110 | 0.9774 | 0.0294 | 0.8092 | 0.6316 | 0.7094 | 4469 | 1054 | 2607 | 83048 | 0.0678 | 0.0776 |
| LightGBM sem recalibração | 0.5000 | 0.8141 | 0.9779 | 0.0306 | 0.7168 | 0.7205 | 0.7186 | 5098 | 2014 | 1978 | 82088 | 0.0807 | 0.0776 |
| MLP sem recalibração | 0.5000 | 0.7832 | 0.9762 | 0.0453 | 0.5818 | 0.8872 | 0.7027 | 6278 | 4513 | 798 | 79589 | 0.1198 | 0.0776 |
| Modelo final (logística + isotônica) | 0.3086 | 0.7882 | 0.9770 | 0.0416 | 0.4664 | 0.9484 | 0.6253 | 6711 | 7678 | 365 | 76424 | 0.1439 | 0.0776 |
