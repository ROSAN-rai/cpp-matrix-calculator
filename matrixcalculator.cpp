#include <iostream>
#include <cmath>
#include <stdexcept>
#include <limits>

class Matrix {
private:
    int rows;
    int cols;
    double** data;

    // Helper method to allocate memory safely
    void allocateMemory() {
        data = new double*[rows];
        for (int i = 0; i < rows; ++i) {
            data[i] = new double[cols]{0.0}; // Default initialize elements to 0.0
        }
    }

    // Helper method to clear memory safely
    void freeMemory() {
        if (data != nullptr) {
            for (int i = 0; i < rows; ++i) {
                delete[] data[i];
            }
            delete[] data;
            data = nullptr;
        }
    }

    // Extracts a smaller sub-matrix by stripping out a target row and column
    Matrix getSubMatrix(int excludeRow, int excludeCol) const {
        Matrix sub(rows - 1, cols - 1);
        int subRow = 0;
        for (int i = 0; i < rows; ++i) {
            if (i == excludeRow) continue;
            int subCol = 0;
            for (int j = 0; j < cols; ++j) {
                if (j == excludeCol) continue;
                sub.data[subRow][subCol] = data[i][j];
                subCol++;
            }
            subRow++;
        }
        return sub;
    }

public:
    // Parameterized Constructor
    Matrix(int r, int c) : rows(r), cols(c) {
        if (rows <= 0 || cols <= 0) {
            throw std::invalid_argument("Matrix dimensions must be positive integers.");
        }
        allocateMemory();
    }

    // Copy Constructor (Deep Copying for stability during returns)
    Matrix(const Matrix& other) : rows(other.rows), cols(other.cols) {
        allocateMemory();
        for (int i = 0; i < rows; ++i) {
            for (int j = 0; j < cols; ++j) {
                data[i][j] = other.data[i][j];
            }
        }
    }

    // Destructor
    ~Matrix() {
        freeMemory();
    }

    // Assignment Operator Overload
    Matrix& operator=(const Matrix& other) {
        if (this != &other) {
            freeMemory();
            rows = other.rows;
            cols = other.cols;
            allocateMemory();
            for (int i = 0; i < rows; ++i) {
                for (int j = 0; j < cols; ++j) {
                    data[i][j] = other.data[i][j];
                }
            }
        }
        return *this;
    }

    // Stream Extractor Overload (Input)
    friend std::istream& operator>>(std::istream& is, Matrix& mat) {
        for (int i = 0; i < mat.rows; ++i) {
            for (int j = 0; j < mat.cols; ++j) {
                std::cout << "Element [" << i + 1 << "][" << j + 1 << "]: ";
                while (!(is >> mat.data[i][j])) {
                    std::cout << "Invalid input. Please enter a valid number: ";
                    is.clear();
                    is.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
                }
            }
        }
        return is;
    }

    // Stream Inserter Overload (Output)
    friend std::ostream& operator<<(std::ostream& os, const Matrix& mat) {
        for (int i = 0; i < mat.rows; ++i) {
            for (int j = 0; j < mat.cols; ++j) {
                os << mat.data[i][j] << "\t";
            }
            os << "\n";
        }
        return os;
    }

    // Matrix Addition
    Matrix operator+(const Matrix& other) const {
        if (rows != other.rows || cols != other.cols) {
            throw std::invalid_argument("Dimension mismatch! Matrices must be of identical sizes for addition.");
        }
        Matrix result(rows, cols);
        for (int i = 0; i < rows; ++i) {
            for (int j = 0; j < cols; ++j) {
                result.data[i][j] = data[i][j] + other.data[i][j];
            }
        }
        return result;
    }

    // Matrix Subtraction
    Matrix operator-(const Matrix& other) const {
        if (rows != other.rows || cols != other.cols) {
            throw std::invalid_argument("Dimension mismatch! Matrices must be of identical sizes for subtraction.");
        }
        Matrix result(rows, cols);
        for (int i = 0; i < rows; ++i) {
            for (int j = 0; j < cols; ++j) {
                result.data[i][j] = data[i][j] - other.data[i][j];
            }
        }
        return result;
    }

    // Matrix Multiplication
    Matrix operator*(const Matrix& other) const {
        if (cols != other.rows) {
            throw std::invalid_argument("Dimension mismatch! Inner dimensions must match for multiplication.");
        }
        Matrix result(rows, other.cols);
        for (int i = 0; i < rows; ++i) {
            for (int j = 0; j < other.cols; ++j) {
                for (int k = 0; k < cols; ++k) {
                    result.data[i][j] += data[i][k] * other.data[k][j];
                }
            }
        }
        return result;
    }

    // Scalar Multiplication (Matrix * scalar)
    Matrix operator*(double scalar) const {
        Matrix result(rows, cols);
        for (int i = 0; i < rows; ++i) {
            for (int j = 0; j < cols; ++j) {
                result.data[i][j] = data[i][j] * scalar;
            }
        }
        return result;
    }

    // Transpose Operation
    Matrix transpose() const {
        Matrix result(cols, rows);
        for (int i = 0; i < rows; ++i) {
            for (int j = 0; j < cols; ++j) {
                result.data[j][i] = data[i][j];
            }
        }
        return result;
    }

    // Recursive Determinant Math Method
    double determinant() const {
        if (rows != cols) throw std::domain_error("Determinant calculation requires a square matrix.");
        
        if (rows == 1) return data[0][0];
        if (rows == 2) return (data[0][0] * data[1][1]) - (data[0][1] * data[1][0]);

        double det = 0.0;
        double sign = 1.0;
        for (int j = 0; j < cols; ++j) {
            Matrix sub = getSubMatrix(0, j);
            det += sign * data[0][j] * sub.determinant();
            sign = -sign;
        }
        return det;
    }

    // Generates the grid of signs and internal values
    Matrix cofactorMatrix() const {
        if (rows != cols) throw std::domain_error("Cofactor matrix generation requires a square matrix.");
        Matrix cof(rows, cols);
        for (int i = 0; i < rows; ++i) {
            for (int j = 0; j < cols; ++j) {
                Matrix sub = getSubMatrix(i, j);
                double sign = ((i + j) % 2 == 0) ? 1.0 : -1.0;
                cof.data[i][j] = sign * sub.determinant();
            }
        }
        return cof;
    }

    // Adjugate is the Transpose of a Cofactor Matrix
    Matrix adjugate() const {
        return this->cofactorMatrix().transpose();
    }

    // Matrix Inversion Computation Function
    Matrix inverse() const {
        double det = this->determinant();
        if (std::abs(det) < 1e-9) { 
            throw std::runtime_error("Matrix is singular (determinant is 0). Matrix inversion cannot happen.");
        }
        return this->adjugate() * (1.0 / det);
    }
};

// Console Interface Menu Layout Function
void printMenu() {
    std::cout << "\n=========================================\n"
              << "          MATRIX CALCULATOR MENU         \n"
              << "=========================================\n"
              << "1. Matrix Addition (A + B)\n"
              << "2. Matrix Subtraction (A - B)\n"
              << "3. Matrix Multiplication (A * B)\n"
              << "4. Scalar Multiplication (A * k)\n"
              << "5. Matrix Transpose (A^T)\n"
              << "6. Calculate Determinant\n"
              << "7. Find Inverse Matrix (A^-1)\n"
              << "8. Exit Application\n"
              << "-----------------------------------------\n"
              << "Enter selection (1-8): ";
}

int main() {
    int choice = 0;
    std::cout << "Welcome to the Object-Oriented Matrix Engine!\n";

    while (true) {
        printMenu();
        if (!(std::cin >> choice)) {
            std::cout << "Invalid menu entry. Shutting down cleanly.\n";
            break;
        }

        if (choice == 8) {
            std::cout << "Thank you for utilizing the Matrix Engine. Goodbye!\n";
            break;
        }

        try {
            int r1, c1, r2, c2;
            switch (choice) {
                case 1: { // Add
                    std::cout << "Enter configuration rows and columns for Matrix A: ";
                    std::cin >> r1 >> c1;
                    Matrix A(r1, c1); std::cin >> A;

                    std::cout << "Enter configuration rows and columns for Matrix B: ";
                    std::cin >> r2 >> c2;
                    Matrix B(r2, c2); std::cin >> B;

                    std::cout << "\nResult Matrix (A + B):\n" << (A + B);
                    break;
                }
                case 2: { // Subtract
                    std::cout << "Enter configuration rows and columns for Matrix A: ";
                    std::cin >> r1 >> c1;
                    Matrix A(r1, c1); std::cin >> A;

                    std::cout << "Enter configuration rows and columns for Matrix B: ";
                    std::cin >> r2 >> c2;
                    Matrix B(r2, c2); std::cin >> B;

                    std::cout << "\nResult Matrix (A - B):\n" << (A - B);
                    break;
                }
                case 3: { // Multiply
                    std::cout << "Enter configuration rows and columns for Matrix A: ";
                    std::cin >> r1 >> c1;
                    Matrix A(r1, c1); std::cin >> A;

                    std::cout << "Enter configuration rows and columns for Matrix B: ";
                    std::cin >> r2 >> c2;
                    Matrix B(r2, c2); std::cin >> B;

                    std::cout << "\nResult Matrix (A * B):\n" << (A * B);
                    break;
                }
                case 4: { // Scalar
                    std::cout << "Enter matrix configurations (rows/columns): ";
                    std::cin >> r1 >> c1;
                    Matrix A(r1, c1); std::cin >> A;
                    
                    double scalar;
                    std::cout << "Enter scalar real number value (k): ";
                    std::cin >> scalar;

                    std::cout << "\nResulting Scalar Matrix:\n" << (A * scalar);
                    break;
                }
                case 5: { // Transpose
                    std::cout << "Enter matrix configurations (rows/columns): ";
                    std::cin >> r1 >> c1;
                    Matrix A(r1, c1); std::cin >> A;

                    std::cout << "\nTransposed Variant Output:\n" << A.transpose();
                    break;
                }
                case 6: { // Determinant
                    std::cout << "Enter matrix dimensions for a square grid: ";
                    std::cin >> r1 >> c1;
                    Matrix A(r1, c1); std::cin >> A;

                    std::cout << "\nCalculated Determinant value: " << A.determinant() << "\n";
                    break;
                }
                case 7: { // Inverse
                    std::cout << "Enter matrix dimensions for a square grid: ";
                    std::cin >> r1 >> c1;
                    Matrix A(r1, c1); std::cin >> A;

                    std::cout << "\nResulting Inverse Matrix Array (A^-1):\n" << A.inverse();
                    break;
                }
                default:
                    std::cout << "Selection out of menu scope range. Try again.\n";
            }
        }
        catch (const std::exception& error) {
            std::cerr << "\nExecution Blocked: " << error.what() << "\n";
        }
    }
    return 0;
}