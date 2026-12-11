import os
import cv2

DATA_DIR = './dynamic_data'

if not os.path.exists(DATA_DIR):
    os.makedirs(DATA_DIR)

number_of_classes = 4
sequences_per_class = 50

start = int(input("Enter start class index: "))

cap = cv2.VideoCapture(0)

for j in range(start, number_of_classes):
    class_dir = os.path.join(DATA_DIR, str(j))
    os.makedirs(class_dir, exist_ok=True)

    print(f'Collecting data for class {j}')

    seq_count = 0

    while seq_count < sequences_per_class:

        # READY SCREEN
        while True:
            ret, frame = cap.read()

            cv2.putText(frame, f'Class {j}', (50, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

            cv2.putText(frame, 'Press S to START recording',
                        (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,0), 2)

            cv2.putText(frame, 'Press Q to EXIT',
                        (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)

            cv2.imshow('frame', frame)

            key = cv2.waitKey(25)

            if key == ord('s'):
                break
            elif key == ord('q'):
                cap.release()
                cv2.destroyAllWindows()
                exit()

        # CREATE SEQUENCE FOLDER
        seq_dir = os.path.join(class_dir, f'seq_{seq_count}')
        os.makedirs(seq_dir, exist_ok=True)

        print(f"Recording sequence {seq_count} for class {j}")

        frame_num = 0

        while True:
            ret, frame = cap.read()

            cv2.putText(frame, f'Recording Seq {seq_count}',
                        (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 2)

            cv2.putText(frame, f'Frames: {frame_num}',
                        (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,0,0), 2)

            cv2.putText(frame, 'Press E to END sequence',
                        (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)

            cv2.imshow('frame', frame)

            key = cv2.waitKey(25)

            # SAVE FRAME
            img_path = os.path.join(seq_dir, f'{frame_num}.jpg')
            cv2.imwrite(img_path, frame)
            frame_num += 1

            if key == ord('e'):
                break

        seq_count += 1

    print(f"Finished class {j}")

cap.release()
cv2.destroyAllWindows()
