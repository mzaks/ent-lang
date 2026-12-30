// Two other ways in Java: each class in a list of its own, and arrays.
import java.util.ArrayList;
import java.util.List;
public class Ways {
  static void swim(float[] x, float[] left, float[] speed, int from, int to) {
    for (int i = from; i < to; i++) { x[i] += speed[i]; float l = left[i] - 0.5f; left[i] = l < 10 ? 100 : l; }
  }
  static void fly(float[] x, float[] left, float[] speed, int from, int to) {
    for (int i = from; i < to; i++) { x[i] += 2 * speed[i]; float l = left[i] - 1.5f; left[i] = l < 10 ? 100 : l; }
  }
  static void all(List<Animal> l) { for (Animal a : l) a.step(); }
  public static void main(String[] args) {
    int n = 1000000, steps = Integer.parseInt(args[1]);
    double best = 1e9, way = 0, energy = 0;
    if (args[0].equals("sorted")) {
      List<Animal> f = new ArrayList<>(), b = new ArrayList<>(), d = new ArrayList<>();
      for (int k = 0; k < 3; k++) for (int i = k; i < n; i += 3) {
        float x = i % 1000, s = 0.25f * (i % 4 + 1);
        if (k == 0) f.add(new Fish(x, s)); else if (k == 1) b.add(new Bird(x, s)); else d.add(new Duck(x, s));
      }
      for (int s = 0; s < steps; s++) { long t = System.nanoTime(); all(f); all(b); all(d); best = Math.min(best, (System.nanoTime() - t) / 1e6); }
      for (var l : List.of(f, b, d)) for (Animal a : l) { way += a.x; energy += a.energy(); }
    } else {
      // fish, then ducks, then birds: who swims lies together, and who flies.
      float[] x = new float[n], left = new float[n], speed = new float[n]; int at = 0, fish = 0, swims = 0;
      for (int k : new int[] {0, 2, 1}) { for (int i = k; i < n; i += 3) { x[at] = i % 1000; left[at] = 100; speed[at++] = 0.25f * (i % 4 + 1); } if (k == 0) fish = at; if (k == 2) swims = at; }
      for (int s = 0; s < steps; s++) { long t = System.nanoTime(); swim(x, left, speed, 0, swims); fly(x, left, speed, fish, n); best = Math.min(best, (System.nanoTime() - t) / 1e6); }
      for (int i = 0; i < n; i++) { way += x[i]; energy += left[i]; }
    }
    System.out.printf("%s places %d energy %d best %.3f ms%n", args[0], (long) way, (long) energy, best);
  }
}
