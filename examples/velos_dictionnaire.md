# Dictionnaire de données — locations de vélos en libre-service

Une ligne = une station pour une journée, sur l'année 2025.

## date
Jour de l'observation, au format AAAA-MM-JJ.

## station
Nom de la station : Gare, Campus, Centre, Parc ou Port. Gare et Campus sont des stations
de trajets domicile-travail ; Parc et Port sont des stations de loisirs.

## meteo
Météo dominante de la journée, relevée à midi : soleil, nuageux ou pluie.

## temperature_c
Température moyenne de la journée en degrés Celsius, mesurée par le capteur municipal.
Le capteur tombe parfois en panne (valeur vide). Une valeur de -40 correspond à un code
d'erreur du capteur et non à une vraie mesure : elle doit être traitée comme manquante.

## week_end
1 si le jour est un samedi ou un dimanche, 0 sinon. Les jours fériés ne sont pas signalés.

## nb_locations
Nombre de vélos empruntés à la station dans la journée. C'est l'indicateur principal suivi
par le service mobilité ; l'objectif est d'anticiper la demande pour répartir les vélos.

## duree_moyenne_min
Durée moyenne d'une location en minutes. Les trajets de loisirs sont plus longs que les
trajets domicile-travail.
