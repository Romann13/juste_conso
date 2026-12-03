import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split



VARIABLES = ["weight", "horsepower", "cylinders"]
TARGET = "conso_l100km"



def train_ai(path="voitures.csv"):

  
    cars = pd.read_csv(path)

    
    X = cars[VARIABLES]
    y = cars[TARGET]

    # séparation données entrainement et test
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # cration modele 
    modele = LinearRegression()

    # on donne les données à l'ia pour l'entrainement
    modele.fit(X_train, y_train)

    # recup voitures test
    test = cars.loc[X_test.index]

    # retourne modele et liste voitures tests
    return modele, test


def read_propositions(text):

    # remplace virgule par point 
    text = text.replace(",", ".")

    # essaye de convertir texte en nombre
    try:
        proposition = float(text)

        # test si positif 
        if proposition > 0:
            return proposition
        else:
            return None

    # si c'est pas un nombre
    except ValueError:
        return None

def compare(proposition_player, proposition_ai, real_value):

    erreur_player = abs(proposition_player - real_value)
    erreur_ai = abs(proposition_ai - real_value)

    if erreur_player < erreur_ai:
        return "player"

    elif erreur_ai < erreur_player:
        return "ai"

    else:
        return "draw"




def play_game(modele,test, nb_rounds=5):

    cars= test.sample(nb_rounds)    # tirage des voitures

    score_player = 0 
    score_ia = 0

    erreurs_player = []     #listes des erreurs pour l'erreur moyenne de chacun
    erreurs_ia = []

    #pour chaque voitures 
    for _, car in cars.iterrows():

        # Afficher les informations de la voiture
        print("\nVoiture :", car["name"])
        print("Poids :", car["weight"], "kg")
        print("Puissance :", car["horsepower"], "ch")
        print("Cylindrée :", car["cylinders"], "cm3\n")

        proposition_player = None

        while proposition_player == None :                                              # demander une estimation au joueur
            prop_text = input("Donnez une estimation du L/100km de cette voiture : ")
            proposition_player = read_propositions(prop_text)

        proposition_ia = modele.predict(pd.DataFrame([car[VARIABLES]]))[0]      # prédiction de l'ia 
        
        real_value = car[TARGET]    # on récup la vrai consomation

        gagnant = compare(proposition_player, proposition_ia,real_value)    # on compare pour savoir qui a gagner 


        #ajout d'un point au gagnat
        if gagnant == "player":
            score_player += 1
        elif gagnant == "ai":
            score_ia += 1  

        # calcul et stockage de l'écart dans une liste pour le joeur et l'ia 
        erreur_player = abs(proposition_player - real_value)
        erreur_ia = abs(proposition_ia - real_value)

        erreurs_player.append(erreur_player)
        erreurs_ia.append(erreur_ia)

        # récap de la manche 
        print("\nConsomation de la voiture :", real_value)
        print("Votre estimation :", proposition_player)
        print("Estimation de l'IA :", round(proposition_ia, 2))
        print("Gagnant :", gagnant)

        print("\nScore : vous", score_player, "-", score_ia, "IA")
        print("\n -----------------------------------------------------")   # pour séparer les manches

    # calcul des erreur moyennes fin de partie
    moyenne_player = sum(erreurs_player) / len(erreurs_player)
    moyenne_ia = sum(erreurs_ia) / len(erreurs_ia)

    # resultats final
    print("\nPartie terminée !")
    print("Votre erreur moyenne :", round(moyenne_player, 2), "L/100 km")
    print("Erreur moyenne de l'IA :", round(moyenne_ia, 2), "L/100 km")
    

#lance le jeu quand on exécute python 
if __name__ == "__main__":  
    modele, test = train_ai()
    play_game(modele, test)
