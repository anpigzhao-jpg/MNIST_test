import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageDraw, ImageOps, ImageTk
import numpy as np
from tensorflow import keras

MODEL_PATH = 'models/mnist_model.keras'

class DigitApp:
    def __init__(self, root):
        self.root = root
        self.root.title('MNIST Digit Classifier')
        self.root.configure(bg='#f2f2f2')

        self.model = keras.models.load_model(MODEL_PATH)

        self.canvas = tk.Canvas(root, width=280, height=280, bg='black', highlightthickness=2, highlightbackground='gray')
        self.canvas.pack(pady=10)
        self.canvas.bind('<B1-Motion>', self.draw)
        self.canvas.bind('<Button-1>', self.start_draw)
        self.canvas.bind('<ButtonRelease-1>', self.stop_draw)

        ttk.Label(root, text='Model input preview (28x28)', font=('Arial', 12, 'bold')).pack(pady=(0, 5))
        self.preview_label = tk.Label(root, width=140, height=140, bg='white', relief='solid', borderwidth=1)
        self.preview_label.pack(pady=(0, 5))
        self.preview_info_var = tk.StringVar(value='Input shape: 28x28x1')
        ttk.Label(root, textvariable=self.preview_info_var, font=('Arial', 10)).pack(pady=(0, 10))

        button_frame = ttk.Frame(root)
        button_frame.pack(pady=5)

        ttk.Button(button_frame, text='Predict', command=self.predict).pack(side='left', padx=5)
        ttk.Button(button_frame, text='Clear', command=self.clear_canvas).pack(side='left', padx=5)

        self.result_var = tk.StringVar(value='Draw a digit and click Predict')
        ttk.Label(root, textvariable=self.result_var, font=('Arial', 16, 'bold')).pack(pady=10)

        self.drawing = False
        self.last_point = None
        self.drawing_img = Image.new('L', (280, 280), 0)

    def start_draw(self, event):
        self.drawing = True
        self.last_point = (event.x, event.y)
        self.draw_stroke(event.x, event.y)

    def draw(self, event):
        if not self.drawing:
            return
        self.draw_stroke(event.x, event.y)

    def stop_draw(self, event):
        self.drawing = False
        self.last_point = None

    def draw_stroke(self, x, y):
        if self.last_point is None:
            self.last_point = (x, y)

        self.canvas.create_line(
            self.last_point[0], self.last_point[1], x, y,
            fill='white', width=18, capstyle=tk.ROUND, smooth=True
        )

        draw = ImageDraw.Draw(self.drawing_img)
        draw.line([self.last_point, (x, y)], fill=255, width=18)
        self.last_point = (x, y)
        self.update_preview()

    def clear_canvas(self):
        self.canvas.delete('all')
        self.drawing_img = Image.new('L', (280, 280), 0)
        self.last_point = None
        self.update_preview()
        self.result_var.set('Draw a digit and click Predict')

    def prepare_input(self):
        img = self.drawing_img.convert('L')

        img = img.point(lambda p: 255 if p > 180 else 0)
        img = img.resize((20, 20), Image.Resampling.LANCZOS)

        arr = np.array(img, dtype='uint8')
        ys, xs = np.where(arr > 0)

        if len(xs) > 0 and len(ys) > 0:
            x_min, x_max = xs.min(), xs.max()
            y_min, y_max = ys.min(), ys.max()
            crop = arr[y_min:y_max + 1, x_min:x_max + 1]
            crop = Image.fromarray(crop)
            crop = crop.resize((18, 18), Image.Resampling.LANCZOS)
            crop_arr = np.array(crop, dtype='uint8')

            canvas = np.zeros((28, 28), dtype='uint8')
            x_offset = (28 - 18) // 2
            y_offset = (28 - 18) // 2
            canvas[y_offset:y_offset + 18, x_offset:x_offset + 18] = crop_arr
            arr = canvas
        else:
            arr = np.zeros((28, 28), dtype='uint8')

        arr = arr.astype('float32') / 255.0
        return arr[..., np.newaxis]

    def update_preview(self):
        arr = self.prepare_input()
        self.show_preview(arr)

    def show_preview(self, arr):
        gray = np.uint8(arr[..., 0] * 255.0)
        size = 140
        cell = max(1, size // 28)
        canvas = np.full((size, size), 255, dtype=np.uint8)

        for y in range(28):
            for x in range(28):
                value = gray[y, x]
                start_y = y * cell
                end_y = min(start_y + cell, size)
                start_x = x * cell
                end_x = min(start_x + cell, size)
                canvas[start_y:end_y, start_x:end_x] = value

        img = Image.fromarray(canvas, mode='L')
        img = ImageOps.expand(img, border=2, fill=255)
        photo = ImageTk.PhotoImage(img)
        self.preview_label.configure(image=photo)
        self.preview_label.image = photo
        self.preview_info_var.set(f'Input shape: {arr.shape[0]}x{arr.shape[1]}x{arr.shape[2]}')

    def predict(self):
        arr = self.prepare_input()
        self.show_preview(arr)

        pred = np.argmax(self.model.predict(arr[np.newaxis, ...], verbose=0), axis=1)[0]
        self.result_var.set(f'Predicted digit: {pred}')

if __name__ == '__main__':
    root = tk.Tk()
    app = DigitApp(root)
    root.mainloop()
