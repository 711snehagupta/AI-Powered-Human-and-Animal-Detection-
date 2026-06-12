import cv2
from ultralytics import YOLO

model = YOLO("yolov8n.pt")

video_path = r"C:\Users\sapna\Downloads\11988321_2160_3840_60fps.mp4"

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Error: Could not open video.")
    exit()

cv2.namedWindow("Detection", cv2.WINDOW_NORMAL)

delay = 30
paused = False
frame_skip = 30

animal_classes = {
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe"
}

unique_person_ids = set()
unique_animal_ids = set()
printed_animals = set()
final_animal_labels = set()

print("""
Controls:
[SPACE] = Pause / Play
[+]     = Speed Up
[-]     = Slow Down
[f]     = Forward 30 Frames
[r]     = Rewind 30 Frames
[q]     = Quit
""")

while True:

    if not paused:

        ret, frame = cap.read()

        if not ret:
            print("Video ended.")
            break

        frame = cv2.resize(frame, (960, 540))

        results = model.track(
            frame,
            conf=0.5,
            imgsz=640,
            persist=True,
            verbose=False
        )

        person_count_frame = 0
        animal_count_frame = 0

        annotated_frame = frame.copy()

        if results and results[0].boxes is not None:

            for box in results[0].boxes:

                cls_id = int(box.cls.item())
                label = model.names[cls_id]

                obj_id = None
                if box.id is not None:
                    obj_id = int(box.id.item())

                x1, y1, x2, y2 = map(int, box.xyxy[0])

                color = (0, 255, 0) if label == "person" else (255, 0, 0)

                cv2.rectangle(
                    annotated_frame,
                    (x1, y1),
                    (x2, y2),
                    color,
                    2
                )

                text = label
                if obj_id is not None:
                    text = f"{label} ID:{obj_id}"

                cv2.putText(
                    annotated_frame,
                    text,
                    (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    color,
                    2
                )

                if obj_id is not None:

                    if label == "person":

                        unique_person_ids.add(obj_id)
                        person_count_frame += 1

                    elif label in animal_classes:

                        unique_animal_ids.add(obj_id)
                        animal_count_frame += 1

                        key = (label, obj_id)

                        if key not in printed_animals:

                            printed_animals.add(key)
                            final_animal_labels.add(label)

                            print(
                                f"Detected Animal: {label} (ID: {obj_id})"
                            )

        cv2.putText(
            annotated_frame,
            f"Persons (Frame): {person_count_frame}",
            (10, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        cv2.putText(
            annotated_frame,
            f"Animals (Frame): {animal_count_frame}",
            (10, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 0, 0),
            2
        )

        cv2.imshow("Detection", annotated_frame)

    wait_time = 0 if paused else delay
    key = cv2.waitKey(wait_time) & 0xFF

    if key == ord('q'):
        print("Quit requested.")
        break

    elif key == 32:
        paused = not paused

        if paused:
            print("Paused")
        else:
            print("Playing")

    elif key == ord('+') or key == ord('='):
        delay = max(1, delay - 10)
        print(f"Faster: Delay = {delay} ms")

    elif key == ord('-'):
        delay += 10
        print(f"Slower: Delay = {delay} ms")

    elif key == ord('f'):

        current = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
        cap.set(cv2.CAP_PROP_POS_FRAMES, current + frame_skip)

        print(f"Forward to frame {current + frame_skip}")

    elif key == ord('r'):

        current = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
        target = max(0, current - frame_skip)

        cap.set(cv2.CAP_PROP_POS_FRAMES, target)

        print(f"Rewind to frame {target}")

cap.release()
cv2.destroyAllWindows()

print("\nFINAL UNIQUE COUNT SUMMARY")
print(f"Unique persons detected: {len(unique_person_ids)}")

if final_animal_labels:

    print("\nAnimal types detected:")

    for animal in sorted(final_animal_labels):
        print(f"- {animal}")

else:
    print("No animals were detected.")
