import cv2
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk
from ultralytics import YOLO
import os
import numpy as np
from datetime import datetime
import json
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
from torchvision import models

class ScratchApp:
    def __init__(self, window, yolo_path, resnet_path):
        self.window = window
        self.window.title("Industrial Inspection Dashboard v25.0 (False Positive Filter)")
        self.window.geometry("1600x900")
        
        # ---------------------------------------------------------
        # 🔧 CONFIGURATION
        # ---------------------------------------------------------
        self.config_file = "inspection_config.json"
        
        self.settings = {
            "conf": 0.25,
            "iou": 0.45,
            "dust_filter": True,
            "clahe": False,
            "tta": False,
            "filter_background": True, # 🟢 Default: ON
            "thresholds": {"SMALL": 1500, "MEDIUM": 5000, "LARGE": 10000},
            "class_map": {
                "0": "Background", 
                "1": "Polish", 
                "2": "No Polish"
            }
        }
        
        self.load_config()
        self.show_crops = tk.BooleanVar(value=False)
        # ---------------------------------------------------------

        self.model_path = yolo_path
        self.resnet_path = resnet_path
        self.current_image_path = None
        self.original_image_cv = None 
        self.display_image_pil = None 
        self.last_results = []
        self.current_sort_col = "ID" 
        self.sort_descending = False

        # --- LOAD YOLO ---
        print(f"🔄 Loading YOLO Model...")
        try:
            self.yolo_model = YOLO(yolo_path, task='detect')
            print("✅ YOLO loaded.")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load YOLO:\n{e}")
            self.window.destroy()
            return

        # --- LOAD RESNET ---
        print(f"🔄 Loading ResNet Model...")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.resnet_model = None
        
        if os.path.exists(resnet_path):
            try:
                state_dict = torch.load(resnet_path, map_location=self.device)
                fc_weight_shape = state_dict["fc.weight"].shape 
                num_classes = fc_weight_shape[0]
                num_inputs = fc_weight_shape[1]
                
                print(f"ℹ️  Architecture: Inputs={num_inputs}, Classes={num_classes}")
                
                if num_inputs == 512: self.resnet_model = models.resnet18(pretrained=False)
                elif num_inputs == 2048: self.resnet_model = models.resnet50(pretrained=False)
                else: self.resnet_model = models.resnet18(pretrained=False)

                self.resnet_model.fc = torch.nn.Linear(self.resnet_model.fc.in_features, num_classes)
                self.resnet_model.load_state_dict(state_dict)
                self.resnet_model.to(self.device)
                self.resnet_model.eval()

            except Exception as e:
                print(f"⚠️ ResNet Load Failed: {e}")
                self.resnet_model = None
        else:
            print("⚠️ ResNet path not found.")

        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        self.setup_ui()
        self.window.protocol("WM_DELETE_WINDOW", self.on_close)

    def load_config(self):
        if os.path.exists(self.config_file):
            try:
                with open(self.config_file, 'r') as f:
                    data = json.load(f)
                    for key in self.settings:
                        if key in data: self.settings[key] = data[key]
            except: pass

    def save_config(self):
        self.settings["conf"] = self.conf_slider.get()
        self.settings["iou"] = self.iou_slider.get()
        self.settings["dust_filter"] = self.use_dust_filter.get()
        self.settings["clahe"] = self.use_clahe.get()
        self.settings["tta"] = self.use_tta.get()
        self.settings["filter_background"] = self.use_bg_filter.get()
        try:
            with open(self.config_file, 'w') as f:
                json.dump(self.settings, f)
        except: pass

    def on_close(self):
        self.save_config()
        self.window.destroy()

    def setup_ui(self):
        self.footer = tk.Frame(self.window, height=50, bg="#1f1f1f", relief=tk.RAISED, bd=2)
        self.footer.pack(side=tk.BOTTOM, fill=tk.X)
        self.footer.pack_propagate(False)

        tk.Label(self.footer, text="OPERATOR:", font=("Consolas", 11, "bold"), bg="#1f1f1f", fg="#888").pack(side=tk.LEFT, padx=(20, 5))
        self.ent_name = tk.Entry(self.footer, font=("Segoe UI", 11), bg="#333", fg="white", insertbackground="white", width=30)
        self.ent_name.insert(0, "SEAN IVAN 231402M") 
        self.ent_name.pack(side=tk.LEFT, pady=10)

        self.lbl_status = tk.Label(self.footer, text="SYSTEM READY", font=("Segoe UI", 11, "bold"), bg="#1f1f1f", fg="#00ff00")
        self.lbl_status.pack(side=tk.RIGHT, padx=20)

        self.left_sidebar = tk.Frame(self.window, width=300, bg="#f0f0f0", relief=tk.RIDGE, bd=1)
        self.left_sidebar.pack(side=tk.LEFT, fill=tk.Y)
        self.left_sidebar.pack_propagate(False) 
        
        self.action_frame = tk.Frame(self.left_sidebar, bg="#f0f0f0") 
        self.action_frame.pack(side=tk.BOTTOM, fill=tk.X, padx=10, pady=20)
        self.controls_frame = tk.Frame(self.left_sidebar, bg="#f0f0f0")
        self.controls_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        tk.Label(self.controls_frame, text="CONTROLS", font=("Segoe UI", 14, "bold"), bg="#f0f0f0", fg="#333").pack(pady=(20, 10))
        self.add_header(self.controls_frame, "INPUT")
        tk.Button(self.controls_frame, text="📂 Import Image", command=self.load_image, font=("Segoe UI", 10), bg="white", height=2).pack(fill=tk.X, padx=15, pady=5)
        
        tk.Button(self.controls_frame, text="⚙ Fix AI Labels", command=self.open_label_editor, font=("Segoe UI", 9, "bold"), bg="#ffcc00").pack(fill=tk.X, padx=15, pady=(5, 5))
        tk.Button(self.controls_frame, text="⚙ Edit Size Rules", command=self.open_threshold_editor, font=("Segoe UI", 9), bg="#e0e0e0").pack(fill=tk.X, padx=15, pady=(0, 10))

        self.add_header(self.controls_frame, "SENSITIVITY")
        tk.Label(self.controls_frame, text="Confidence:", bg="#f0f0f0", anchor="w").pack(fill=tk.X, padx=20)
        self.conf_slider = tk.Scale(self.controls_frame, from_=0.01, to=1.0, resolution=0.01, orient=tk.HORIZONTAL, bg="#f0f0f0")
        self.conf_slider.set(self.settings["conf"])
        self.conf_slider.pack(fill=tk.X, padx=15)
        
        tk.Label(self.controls_frame, text="IoU Threshold:", bg="#f0f0f0", anchor="w").pack(fill=tk.X, padx=20)
        self.iou_slider = tk.Scale(self.controls_frame, from_=0.01, to=1.0, resolution=0.01, orient=tk.HORIZONTAL, bg="#f0f0f0")
        self.iou_slider.set(self.settings["iou"])
        self.iou_slider.pack(fill=tk.X, padx=15)

        self.add_header(self.controls_frame, "FILTERS")
        
        # 🟢 NEW: BACKGROUND FILTER
        self.use_bg_filter = tk.BooleanVar(value=self.settings.get("filter_background", True))
        tk.Checkbutton(self.controls_frame, text="Hide 'Background' (AI)", var=self.use_bg_filter, bg="#f0f0f0", font=("Segoe UI", 9, "bold")).pack(anchor="w", padx=15)

        self.use_dust_filter = tk.BooleanVar(value=self.settings["dust_filter"])
        tk.Checkbutton(self.controls_frame, text="Ignore Dust (< 1.5 AR)", var=self.use_dust_filter, bg="#f0f0f0").pack(anchor="w", padx=15)
        self.use_clahe = tk.BooleanVar(value=self.settings["clahe"])
        tk.Checkbutton(self.controls_frame, text="Contrast Boost (CLAHE)", var=self.use_clahe, bg="#f0f0f0", fg="blue").pack(anchor="w", padx=15)
        self.use_tta = tk.BooleanVar(value=self.settings["tta"])
        tk.Checkbutton(self.controls_frame, text="High Precision (TTA)", var=self.use_tta, bg="#f0f0f0").pack(anchor="w", padx=15)
        
        tk.Checkbutton(self.controls_frame, text="Show AI Crops (Debug)", var=self.show_crops, bg="#f0f0f0", fg="red").pack(anchor="w", padx=15, pady=5)

        tk.Button(self.action_frame, text="▶ RUN ANALYSIS", command=self.run_analysis, bg="#28a745", fg="white", font=("Segoe UI", 11, "bold"), height=2).pack(fill=tk.X, pady=5)
        tk.Button(self.action_frame, text="💾 SAVE REPORT", command=self.save_report, bg="#007bff", fg="white", font=("Segoe UI", 11, "bold"), height=2).pack(fill=tk.X, pady=5)

        self.right_sidebar = tk.Frame(self.window, width=500, bg="#2b2b2b")
        self.right_sidebar.pack(side=tk.RIGHT, fill=tk.Y)
        self.right_sidebar.pack_propagate(False)

        tk.Label(self.right_sidebar, text="DECISION LOG", font=("Segoe UI", 12, "bold"), bg="#2b2b2b", fg="#eee").pack(pady=(20, 10))

        style = ttk.Style()
        style.theme_use("clam")
        style.configure("Treeview", background="#333", foreground="white", fieldbackground="#333", font=("Consolas", 9))
        style.configure("Treeview.Heading", background="#444", foreground="white", font=("Segoe UI", 9, "bold"))
        
        cols = ("ID", "Area", "SizeClass", "AI_Dec", "Coords")
        self.tree = ttk.Treeview(self.right_sidebar, columns=cols, show="headings")
        
        self.tree.heading("ID", text="#", command=lambda: self.sort_by_column("ID"))
        self.tree.heading("Area", text="Area (px)", command=lambda: self.sort_by_column("Area"))
        self.tree.heading("SizeClass", text="Size Class", command=lambda: self.sort_by_column("SizeClass"))
        self.tree.heading("AI_Dec", text="AI Decision", command=lambda: self.sort_by_column("AI_Dec"))
        self.tree.heading("Coords", text="Box [x1,y1...]", command=lambda: self.sort_by_column("Coords"))
        
        self.tree.column("ID", width=30, anchor="center")
        self.tree.column("Area", width=70, anchor="center")
        self.tree.column("SizeClass", width=80, anchor="center")
        self.tree.column("AI_Dec", width=140, anchor="center")
        self.tree.column("Coords", width=120, anchor="center")
        
        scrollbar = ttk.Scrollbar(self.right_sidebar, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscroll=scrollbar.set)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(10,0), pady=10)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y, pady=10, padx=(0,5))

        self.center_panel = tk.Frame(self.window, bg="#333")
        self.center_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.canvas_frame = tk.Frame(self.center_panel, bg="#333")
        self.canvas_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        self.canvas_frame.pack_propagate(False)
        self.lbl_img = tk.Label(self.canvas_frame, text="Load Image...", bg="#333", fg="#666", font=("Segoe UI", 16))
        self.lbl_img.pack(expand=True, fill=tk.BOTH)
        self.window.bind("<Configure>", self.on_resize)

    def add_header(self, parent, text):
        tk.Label(parent, text=text, font=("Segoe UI", 9, "bold"), fg="#888", bg="#f0f0f0", anchor="w").pack(fill=tk.X, padx=20, pady=(15, 5))
        
    def open_threshold_editor(self):
        editor = tk.Toplevel(self.window)
        editor.title("Edit Size Thresholds")
        editor.geometry("350x300")
        editor.grab_set()
        
        tk.Label(editor, text="Set Max Pixel Area for Categories", font=("Segoe UI", 10, "bold")).pack(pady=10)
        
        def make_entry(label_text, key):
            frame = tk.Frame(editor)
            frame.pack(fill=tk.X, padx=20, pady=5)
            tk.Label(frame, text=label_text, width=20, anchor="w").pack(side=tk.LEFT)
            ent = tk.Entry(frame)
            ent.insert(0, str(self.settings["thresholds"][key]))
            ent.pack(side=tk.RIGHT, expand=True, fill=tk.X)
            return ent

        ent_small = make_entry("Small (<):", "SMALL")
        ent_medium = make_entry("Medium (<):", "MEDIUM")
        ent_large = make_entry("Large (<):", "LARGE")
        
        def save_config_popup():
            try:
                s = int(ent_small.get())
                m = int(ent_medium.get())
                l = int(ent_large.get())
                if not (s < m < l):
                    messagebox.showerror("Error", "Values must increase.")
                    return
                self.settings["thresholds"]["SMALL"] = s
                self.settings["thresholds"]["MEDIUM"] = m
                self.settings["thresholds"]["LARGE"] = l
                self.save_config() 
                messagebox.showinfo("Success", "Thresholds updated!")
                editor.destroy()
            except ValueError:
                messagebox.showerror("Error", "Enter valid numbers.")

        tk.Button(editor, text="Save Criteria", command=save_config_popup, bg="#007bff", fg="white").pack(pady=10, fill=tk.X, padx=20)

    def open_label_editor(self):
        editor = tk.Toplevel(self.window)
        editor.title("Fix AI Labels (Swapper)")
        editor.geometry("350x300")
        editor.grab_set()
        
        tk.Label(editor, text="Map AI Numbers to Correct Names", font=("Segoe UI", 10, "bold")).pack(pady=10)
        tk.Label(editor, text="If 'Polish' shows as 'Background', swap them here!", fg="#666").pack(pady=(0,10))
        
        def make_entry(label_text, key):
            frame = tk.Frame(editor)
            frame.pack(fill=tk.X, padx=20, pady=5)
            tk.Label(frame, text=label_text, width=15, anchor="w").pack(side=tk.LEFT)
            ent = tk.Entry(frame)
            current_val = self.settings["class_map"].get(str(key), f"Class {key}")
            ent.insert(0, current_val)
            ent.pack(side=tk.RIGHT, expand=True, fill=tk.X)
            return ent

        ent_0 = make_entry("AI Class 0:", 0)
        ent_1 = make_entry("AI Class 1:", 1)
        ent_2 = make_entry("AI Class 2:", 2)

        def save_labels():
            self.settings["class_map"]["0"] = ent_0.get()
            self.settings["class_map"]["1"] = ent_1.get()
            self.settings["class_map"]["2"] = ent_2.get()
            self.save_config()
            messagebox.showinfo("Success", "Labels updated! Run analysis again.")
            editor.destroy()

        tk.Button(editor, text="Save Labels", command=save_labels, bg="#ffcc00", fg="black").pack(pady=10, fill=tk.X, padx=20)

    def load_image(self):
        path = filedialog.askopenfilename(filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp")])
        if path:
            self.current_image_path = path
            self.original_image_cv = cv2.imread(path)
            img_rgb = cv2.cvtColor(self.original_image_cv, cv2.COLOR_BGR2RGB)
            self.display_image_pil = Image.fromarray(img_rgb)
            self.update_display()
            self.lbl_status.config(text="IMAGE LOADED", fg="cyan")
            for item in self.tree.get_children(): self.tree.delete(item)

    def on_resize(self, event):
        if event.widget == self.window: 
            if self.display_image_pil: self.update_display()

    def update_display(self):
        if not self.display_image_pil: return
        w_canvas = self.canvas_frame.winfo_width()
        h_canvas = self.canvas_frame.winfo_height()
        if w_canvas < 50 or h_canvas < 50: return 
        img_copy = self.display_image_pil.copy()
        img_copy.thumbnail((w_canvas, h_canvas), Image.Resampling.LANCZOS)
        self.photo = ImageTk.PhotoImage(img_copy)
        self.lbl_img.config(image=self.photo, text="")

    def enhance_contrast(self, img_cv):
        lab = cv2.cvtColor(img_cv, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
        cl = clahe.apply(l)
        return cv2.cvtColor(cv2.merge((cl,a,b)), cv2.COLOR_LAB2BGR)

    def predict_resnet_category(self, crop_img):
        if self.resnet_model is None: return "N/A", "N/A"
        input_tensor = self.transform(crop_img) 
        input_batch = input_tensor.unsqueeze(0).to(self.device)
        with torch.no_grad():
            output = self.resnet_model(input_batch)
            probs = F.softmax(output, dim=1)
            conf, predicted = torch.max(probs, 1)
            class_idx = predicted.item()
            conf_score = conf.item() * 100 

        label = self.settings["class_map"].get(str(class_idx), f"Class {class_idx}")
        return label, f"{label} ({conf_score:.0f}%)"
    
    def get_size_category(self, area):
        if area < self.settings["thresholds"]["SMALL"]: return "SMALL"
        elif area < self.settings["thresholds"]["MEDIUM"]: return "MEDIUM"
        elif area < self.settings["thresholds"]["LARGE"]: return "LARGE"
        else: return "CRITICAL"

    def sort_by_column(self, col_name):
        if not self.last_results: return
        if self.current_sort_col == col_name: self.sort_descending = not self.sort_descending
        else:
            self.current_sort_col = col_name
            self.sort_descending = True 
            if col_name == "ID" or col_name == "Coords": self.sort_descending = False

        arrow = "▼" if self.sort_descending else "▲"
        for col in self.tree["columns"]: self.tree.heading(col, text=col)
        
        if col_name == "ID": self.tree.heading("ID", text=f"# {arrow}")
        elif col_name == "Area": self.tree.heading("Area", text=f"Area (px) {arrow}")
        elif col_name == "SizeClass": self.tree.heading("SizeClass", text=f"Size Class {arrow}")
        elif col_name == "AI_Dec": self.tree.heading("AI_Dec", text=f"AI Decision {arrow}")
        
        if col_name == "ID": key_func = lambda x: x[0]
        elif col_name == "Area": key_func = lambda x: x[6] * x[7] 
        elif col_name == "SizeClass": key_func = lambda x: x[8] 
        elif col_name == "AI_Dec": key_func = lambda x: x[9] 
        elif col_name == "Coords": key_func = lambda x: (x[2], x[1])

        self.last_results.sort(key=key_func, reverse=self.sort_descending)
        self.refresh_tree()

    def refresh_tree(self):
        for item in self.tree.get_children(): self.tree.delete(item)
        for res in self.last_results:
            id_val, x1, y1, x2, y2, conf, w, h, size_cat, ai_cat = res
            area = w * h
            self.tree.insert("", "end", values=(
                id_val, 
                area,
                size_cat,
                ai_cat,
                f"[{x1}, {y1}, {x2}, {y2}]"
            ))

    def run_analysis(self):
        if self.original_image_cv is None: return
        self.lbl_status.config(text="PROCESSING...", fg="yellow")
        self.window.update()

        for item in self.tree.get_children(): self.tree.delete(item)
        img_h, img_w = self.original_image_cv.shape[:2]
        proc_img = self.enhance_contrast(self.original_image_cv) if self.use_clahe.get() else self.original_image_cv.copy()

        results = self.yolo_model.predict(
            proc_img, imgsz=1280, conf=self.conf_slider.get(), iou=self.iou_slider.get(),
            augment=self.use_tta.get(), verbose=False
        )[0]

        annotated_frame = self.original_image_cv.copy()
        self.last_results = []
        
        count = 0
        for box in results.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            conf = box.conf.item()
            width, height = x2 - x1, y2 - y1
            
            if x1 < 0: x1 = 0
            if y1 < 0: y1 = 0
            if x2 > img_w: x2 = img_w
            if y2 > img_h: y2 = img_h
            
            aspect = max(width, height) / (min(width, height) + 1e-6)
            if self.use_dust_filter.get():
                if aspect < 1.5 or (width * height) < 50: continue

            # 🟢 Get ResNet Prediction
            crop = self.original_image_cv[y1:y2, x1:x2]
            
            if self.show_crops.get():
                cv2.imshow(f"Crop #{count+1}", crop)

            try:
                crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                # Returns (Raw Label, Display Text)
                raw_label, ai_decision_text = self.predict_resnet_category(crop_rgb)
            except:
                raw_label, ai_decision_text = "Error", "Error"

            # 🟢 FILTER LOGIC: Skip if it's background AND filter is ON
            if self.use_bg_filter.get() and "background" in raw_label.lower():
                continue

            count += 1
            area = width * height
            size_category = self.get_size_category(area)

            # 🟢 COLOR LOGIC
            color = (0, 255, 0) # Green
            if "no polish" in raw_label.lower() or size_category == "CRITICAL":
                color = (0, 0, 255) # Red
            
            self.last_results.append((count, x1, y1, x2, y2, conf, width, height, size_category, ai_decision_text))
            
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(annotated_frame, f"#{count} {ai_decision_text}", (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        img_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
        self.display_image_pil = Image.fromarray(img_rgb)
        self.update_display()
        self.refresh_tree()
        self.current_sort_col = "ID" 

        if count > 0:
            self.lbl_status.config(text=f"ANALYSIS COMPLETE: {count} ITEMS", fg="#55ff55")
        else:
            self.lbl_status.config(text="PASS: CLEAN SURFACE", fg="#55ff55")

    def save_report(self):
        if not self.last_results: return
        path = filedialog.asksaveasfilename(defaultextension=".txt", filetypes=[("Text File", "*.txt")])
        if path:
            with open(path, "w") as f:
                f.write(f"INSPECTION REPORT\nOperator: {self.ent_name.get()}\nTime: {datetime.now()}\n")
                f.write("-" * 90 + "\n")
                f.write(f"{'ID':<5} | {'Size Class':<12} | {'AI Decision':<15} | {'Area':<10} | {'Coords':<20}\n")
                f.write("-" * 90 + "\n")
                for res in self.last_results:
                    id_val, x1, y1, x2, y2, conf, w, h, size_cat, ai_cat = res
                    area = w * h
                    f.write(f"#{id_val:<4} | {size_cat:<12} | {ai_cat:<15} | {area:<10} | [{x1},{y1},{x2},{y2}]\n")
            messagebox.showinfo("Saved", "Report exported.")

if __name__ == "__main__":
    YOLO_PATH = "models/best.pt"
    RESNET_PATH = "models/resnet18_classifier.pth"
    root = tk.Tk()
    app = ScratchApp(root, YOLO_PATH, RESNET_PATH)
    root.mainloop()