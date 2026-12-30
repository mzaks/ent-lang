// The pond with classes: java Pond.java [animals] [steps]
import java.util.ArrayList;
import java.util.List;

abstract class Animal {
  protected float x;
  protected float speed;
  private float energy = 100;

  Animal(float x, float speed) { this.x = x; this.speed = speed; }

  abstract void step();

  protected void tire(float by) {
    energy -= by;
    if (energy < 10) energy = 100;  // it eats
  }
  float energy() { return energy; }
}

class Fish extends Animal {
  Fish(float x, float speed) { super(x, speed); }
  void step() { x += speed; tire(0.5f); }
}

class Bird extends Animal {
  Bird(float x, float speed) { super(x, speed); }
  void step() { x += 2 * speed; tire(1.5f); }
}

// It swims like a fish and flies like a bird, but it can only have one
// parent. So what a fish does stands here once more.
class Duck extends Bird {
  Duck(float x, float speed) { super(x, speed); }
  void step() { x += speed; tire(0.5f); super.step(); }
}

public class Pond {
  public static void main(String[] args) {
    int n = args.length > 0 ? Integer.parseInt(args[0]) : 1000000;
    int steps = args.length > 1 ? Integer.parseInt(args[1]) : 100;
    List<Animal> animals = new ArrayList<>();
    for (int i = 0; i < n; i++) {
      float x = i % 1000, speed = 0.25f * (i % 4 + 1);
      animals.add(switch (i % 3) {
        case 0 -> new Fish(x, speed);
        case 1 -> new Bird(x, speed);
        default -> new Duck(x, speed);
      });
    }
    double best = 1e9;
    for (int s = 0; s < steps; s++) {
      long from = System.nanoTime();
      for (Animal a : animals) a.step();
      best = Math.min(best, (System.nanoTime() - from) / 1e6);
    }
    double way = 0, energy = 0;
    for (Animal a : animals) { way += a.x; energy += a.energy(); }
    System.out.println("places " + (long) way + ", energy " + (long) energy);
    System.err.println("best step " + best + " ms");
  }
}
