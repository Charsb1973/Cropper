import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk, ImageDraw, ImageFilter
import cv2
import numpy as np

# Variable globale pour stocker les pixels des contours détectés
pixelcontours = []

class ImageEditor:
    def __init__(self, root):
        self.root = root
        self.root.title("Éditeur d'image avancé")
        self.root.geometry("800x600")
        self.root.resizable(False, False)
        
        # Canevas d'affichage de l'image
        self.canvas = tk.Canvas(root, bg="white", width=800, height=500)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        
        # Cadre pour les options
        self.frame_check = tk.Frame(root)
        self.frame_check.pack(pady=5)
        
        # Checkbox "Suivre contour" : pour ajuster la sélection aux contours détectés
        self.suivre_contour_var = tk.BooleanVar()
        self.checkbox_suivre_contour = tk.Checkbutton(self.frame_check, text="Suivre contour", variable=self.suivre_contour_var)
        self.checkbox_suivre_contour.pack(side=tk.LEFT, padx=5)
        
        # Checkbox "Améliorer les contours" : pour appliquer un flou sur le masque du contour
        self.contour_var = tk.BooleanVar()
        self.checkbox_contour = tk.Checkbutton(self.frame_check, text="Améliorer les contours", variable=self.contour_var)
        self.checkbox_contour.pack(side=tk.LEFT, padx=5)
        
        # Checkbox "Inverser la sélection"
        self.invert_var = tk.BooleanVar()
        self.checkbox_invert = tk.Checkbutton(self.frame_check, text="Inverser la sélection", variable=self.invert_var)
        self.checkbox_invert.pack(side=tk.LEFT)
        
        # Cadre pour les actions
        self.frame_action = tk.Frame(root)
        self.frame_action.pack(pady=5)
        
        self.btn_crop = tk.Button(self.frame_action, text="Découper la sélection", command=self.crop_image, state=tk.DISABLED)
        self.btn_crop.pack(side=tk.LEFT, padx=5)
        
        self.btn_undo = tk.Button(self.frame_action, text="Retour", command=self.undo_last_action, state=tk.DISABLED)
        self.btn_undo.pack(side=tk.LEFT, padx=5)
        
        # Cadre pour charger et sauvegarder l'image
        self.frame_save = tk.Frame(root)
        self.frame_save.pack(pady=5)
        
        self.btn_select = tk.Button(self.frame_save, text="Sélectionner une image", command=self.load_image)
        self.btn_select.pack(side=tk.LEFT, padx=5)
        
        self.btn_save = tk.Button(self.frame_save, text="Enregistrer l'image", command=self.save_image, state=tk.DISABLED)
        self.btn_save.pack(side=tk.LEFT, padx=5)
        
        # Variables d'image et pour la sélection
        self.image = None                # Image affichée (PIL)
        self.original_image = None       # Image originale modifiée
        self.previous_image = None       # Pour le retour en arrière
        self.img_tk = None               # Image Tkinter pour affichage
        self.points = []                 # Liste de points (x,y) sélectionnés par l'utilisateur
        self.polyline = None             # Ligne tracée sur le canevas
        
        # Liens aux événements de la souris pour la sélection
        self.canvas.bind("<ButtonPress-1>", self.start_draw)
        self.canvas.bind("<B1-Motion>", self.draw_lasso)
        self.canvas.bind("<ButtonRelease-1>", self.end_draw)

    def load_image(self):
        """Charge une image, la redimensionne, l'affiche et détecte automatiquement les contours."""
        file_path = filedialog.askopenfilename(filetypes=[("Images", "*.png;*.jpg;*.jpeg")])
        if file_path:
            self.original_image = Image.open(file_path).convert("RGBA")
            self.previous_image = self.original_image.copy()
            self.original_image = self.resize_image(self.original_image)
            self.display_image(self.original_image)
            self.detect_contours()  # Détection automatique dès chargement
            self.btn_crop.config(state=tk.NORMAL)
            self.btn_undo.config(state=tk.DISABLED)

    def resize_image(self, image):
        """Redimensionne l'image pour qu'elle corresponde à la taille fixe du canevas (800x500)."""
        canvas_width, canvas_height = 800, 500
        img_width, img_height = image.size
        ratio = min(canvas_width / img_width, canvas_height / img_height)
        new_width = int(img_width * ratio)
        new_height = int(img_height * ratio)
        return image.resize((new_width, new_height), Image.Resampling.LANCZOS)

    def display_image(self, image):
        """Affiche l'image sur le canevas Tkinter."""
        self.img_tk = ImageTk.PhotoImage(image)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor=tk.NW, image=self.img_tk)

    def detect_contours(self):
        """
        Détecte les contours de l'image à l'aide de OpenCV et stocke
        chaque pixel du contour dans la variable globale 'pixelcontours'.
        Pour récupérer tous les pixels, on utilise cv2.CHAIN_APPROX_NONE.
        """
        global pixelcontours
        if not self.original_image:
            print("Erreur : Aucune image chargée.")
            return

        # Conversion de l'image PIL au format OpenCV
        img_cv = np.array(self.original_image)
        gray = cv2.cvtColor(img_cv, cv2.COLOR_RGBA2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        
        # Trouver les contours en récupérant tous les pixels de contour
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        
        # On stocke chaque pixel du contour comme (x, y)
        pixelcontours = [(int(point[0][0]), int(point[0][1])) for contour in contours for point in contour]
        
        # Pour visualiser les contours, on peut les dessiner en une seule ligne de pixel :
        cv2.drawContours(img_cv, contours, -1, (0, 255, 0), 1)
        cv2.imshow("Contours détectés", img_cv)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    def enhance_contours(self, mask):
        """Applique une amélioration sur le masque via un flou gaussien en redessinant la sélection."""
        draw = ImageDraw.Draw(mask)
        draw.polygon(self.points, outline=255, width=5)
        return mask.filter(ImageFilter.GaussianBlur(2))
    
    def start_draw(self, event):
        """Démarre la sélection libre en enregistrant le premier point."""
        self.points = [(event.x, event.y)]
        if self.polyline:
            self.canvas.delete(self.polyline)

    def draw_lasso(self, event):
        """Ajoute les points de la souris à la sélection libre et trace la ligne."""
        self.points.append((event.x, event.y))
        if self.polyline:
            self.canvas.delete(self.polyline)
        self.polyline = self.canvas.create_line(self.points, fill="red", width=2)

    def end_draw(self, event):
        """Ferme la sélection en reliant le dernier point au premier."""
        if self.points:
            self.points.append(self.points[0])

    def crop_image(self):
        """
        Découpe la sélection libre. Si la checkbox "Suivre contour" est activée,
        chaque point de la sélection est comparé avec les pixels détectés dans 'pixelcontours'.
        Si l'écart (somme des différences absolues en x et y) est inférieur ou égal à 'max_ecart',
        le point de la sélection est remplacé par le pixel de contour.
        """
        if not self.original_image or not self.points:
            print("Erreur : Aucun point sélectionné !")
            return

        self.previous_image = self.original_image.copy()

        # Définir l'écart maximal (modifiez cette valeur pour ajuster la sensibilité)
        max_ecart = 5

        # Si "Suivre contour" est activé, ajuster la sélection aux pixels du contour
        if self.suivre_contour_var.get():
            adjusted_points = []
            for px, py in self.points:
                # La distance de Manhattan est utilisée ici
                closest_point = min(pixelcontours, key=lambda p: abs(p[0]-px) + abs(p[1]-py), default=(px, py))
                if abs(closest_point[0]-px) + abs(closest_point[1]-py) <= max_ecart:
                    adjusted_points.append(closest_point)
                else:
                    adjusted_points.append((px, py))
            self.points = adjusted_points

        # Création d'un masque pour la sélection
        mask = Image.new("L", self.original_image.size, 255 if self.invert_var.get() else 0)
        draw = ImageDraw.Draw(mask)
        draw.polygon(self.points, outline=255, fill=255 if not self.invert_var.get() else 0)
        
        # Si l'option "Améliorer les contours" est activée, appliquer le flou gaussien
        if self.contour_var.get():
            mask = self.enhance_contours(mask)
        
        # Appliquer le masque à l'image de base
        final_image = Image.composite(self.original_image,
                                      Image.new("RGBA", self.original_image.size, (0, 0, 0, 0)),
                                      mask)
        
        self.original_image = final_image
        self.display_image(final_image)
        
        self.btn_save.config(state=tk.NORMAL)
        self.btn_undo.config(state=tk.NORMAL)

    def save_image(self):
        """Enregistre l'image modifiée dans un fichier."""
        if self.original_image:
            file_path = filedialog.asksaveasfilename(defaultextension=".png",
                                                     filetypes=[("PNG files", "*.png"), 
                                                                ("JPEG files", "*.jpg;*.jpeg")])
            if file_path:
                self.original_image.save(file_path)

    def undo_last_action(self):
        """Annule la dernière action en restaurant l'image précédente."""
        if self.previous_image:
            self.original_image = self.previous_image
            self.display_image(self.previous_image)
            self.btn_undo.config(state=tk.DISABLED)

if __name__ == "__main__":
    root = tk.Tk()
    app = ImageEditor(root)
    root.mainloop()
