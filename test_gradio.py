# test_gradio.py
import gradio as gr
import sys

print(f"Python version: {sys.version}")
print(f"Gradio version: {gr.__version__}")
print(f"Gradio path: {gr.__file__}") # See where it's loading from

print("-" * 20)
print(f"'RangeSlider' in dir(gr): {'RangeSlider' in dir(gr)}")
print(f"'Slider' in dir(gr): {'Slider' in dir(gr)}")
print("-" * 20)

try:
    slider_instance = gr.Slider()
    print("gr.Slider() created successfully.")
    rangeslider_instance = gr.RangeSlider() # This is the line that fails in app.py
    print("gr.RangeSlider() created successfully.")

    with gr.Blocks() as demo:
        gr.Markdown("Minimal Test")
        gr.RangeSlider(label="Test Range") # Try creating inside Blocks context

    print("Blocks context with gr.RangeSlider created successfully.")

except AttributeError as e:
    print(f"\n>>> FAILED with AttributeError: {e}")
except Exception as e:
    print(f"\n>>> FAILED with other Exception: {e}")

print("\nTest finished.")