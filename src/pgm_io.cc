#include "pgm_io.h"

#include <cctype>
#include <fstream>
#include <istream>

namespace pgm {
namespace {

// Reads one whitespace-delimited token, skipping '#' comments. Consumes the
// single whitespace character that ends the token.
bool ReadToken(std::istream& in, std::string* token) {
  token->clear();
  char c;
  while (in.get(c)) {
    if (c == '#') {
      std::string skipped;
      std::getline(in, skipped);
      continue;
    }
    if (!std::isspace(static_cast<unsigned char>(c))) {
      token->push_back(c);
      break;
    }
  }
  if (token->empty()) return false;
  while (in.get(c)) {
    if (std::isspace(static_cast<unsigned char>(c))) break;
    token->push_back(c);
  }
  return true;
}

}  // namespace

bool Read(const std::string& path, Image* image) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return false;

  std::string magic, width, height, max_value;
  if (!ReadToken(in, &magic) || magic != "P5") return false;
  if (!ReadToken(in, &width) || !ReadToken(in, &height) ||
      !ReadToken(in, &max_value)) {
    return false;
  }
  image->width = std::stoi(width);
  image->height = std::stoi(height);
  if (image->width <= 0 || image->height <= 0 || std::stoi(max_value) != 255) {
    return false;
  }

  image->pixels.resize(static_cast<size_t>(image->width) * image->height);
  in.read(reinterpret_cast<char*>(image->pixels.data()),
          static_cast<std::streamsize>(image->pixels.size()));
  return static_cast<size_t>(in.gcount()) == image->pixels.size();
}

bool Write(const std::string& path, const Image& image) {
  std::ofstream out(path, std::ios::binary);
  if (!out) return false;
  out << "P5\n" << image.width << " " << image.height << "\n255\n";
  out.write(reinterpret_cast<const char*>(image.pixels.data()),
            static_cast<std::streamsize>(image.pixels.size()));
  return static_cast<bool>(out);
}

}  // namespace pgm
