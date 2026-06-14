import cv2

for index in [0, 1]:
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    print("Testing camera", index)

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed camera", index)
            break

        cv2.putText(frame, f"Camera index: {index}", (30, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.imshow(f"Camera {index}", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()