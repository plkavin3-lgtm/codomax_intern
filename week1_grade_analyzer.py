# Function to calculate grade based on average marks
def calculate_grade(average):
    if average >= 90:
        return "A+"
    elif average >= 80:
        return "A"
    elif average >= 70:
        return "B"
    elif average >= 60:
        return "C"
    elif average >= 50:
        return "D"
    else:
        return "F"

# Function to check pass/fail status (assuming 40 is the pass mark per subject)
def check_status(marks_list):
    for mark in marks_list:
        if mark < 40:
            return "Fail"
    return "Pass"

# Function to collect student data
def get_student_data():
    students = [] # List to store multiple student dictionaries
    num_students = int(input("Enter the number of students: "))
    num_subjects = int(input("Enter the number of subjects: "))

    for i in range(num_students):
        print(f"\n--- Enter details for Student {i + 1} ---")
        name = input("Student Name: ")
        marks = []

        for j in range(num_subjects):
            while True:
                try:
                    mark = float(input(f"Enter mark for Subject {j + 1} (0-100): "))
                    if 0 <= mark <= 100:
                        marks.append(mark)
                        break
                    else:
                        print("Invalid mark! Please enter a value between 0 and 100.")
                except ValueError:
                    print("Please enter a valid number.")

        total = sum(marks)
        average = total / num_subjects
        status = check_status(marks)
        grade = calculate_grade(average) if status == "Pass" else "F"

        # Storing each student's info in a Dictionary
        student_record = {
            "name": name,
            "marks": marks,
            "total": total,
            "average": round(average, 2),
            "grade": grade,
            "status": status
        }
        students.append(student_record)

    return students

# Function to display the final performance report
def display_report(students):
    print("\n" + "=" * 65)
    print("              STUDENT GRADE ANALYZER REPORT")
    print("=" * 65)
    print(f"{'Name':<15} {'Total':<10} {'Average':<10} {'Grade':<8} {'Status':<8}")
    print("-" * 65)

    passed_count = 0
    for s in students:
        print(f"{s['name']:<15} {s['total']:<10.2f} {s['average']:<10.2f} {s['grade']:<8} {s['status']:<8}")
        if s['status'] == "Pass":
            passed_count += 1

    print("-" * 65)
    print(f"Total Students: {len(students)} | Passed: {passed_count} | Failed: {len(students) - passed_count}")
    print("=" * 65)

# Main program execution
if __name__ == "__main__":
    print("Welcome to Student Grade Analyzer!")
    student_records = get_student_data()
    display_report(student_records)
